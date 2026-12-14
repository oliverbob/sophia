// sophia code (sophiacode) — terminal client for the sophia agent server.
//
// Interactive REPL and headless (-p) mode against a sophia server's
// OpenAI-compatible API. Build mode reuses the server-side agent loop
// (tools + workspace) via /v1/agent; Plan mode is plain chat completions.
//
// Copyright © 2026 Bob Reyes | Datu Gyud. Licensed under the Business Source
// License 1.1 (see LICENSE-SOPHIA): free for personal, academic, and
// sub-$1M-total-finance production use; converts to Apache-2.0 after 4 years.
#include <nlohmann/json.hpp>

#include "seppia/skills.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <array>
#include <csignal>
#include <cstdint>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

constexpr const char* k_sophia_version = "0.0.1";  // pre-alpha

namespace {

std::atomic<bool> g_cancel{false};

void on_sigint(int) { g_cancel.store(true); }

// Streaming handoff: the blocking curl/SSE read runs on a worker thread and
// pushes normalized events here; the UI thread drains the queue every tick so
// it keeps rendering and reading keys while the agent is busy. g_strm_pid lets
// Esc/Ctrl-C kill curl to interrupt a stream (fgets alone would not unblock).
struct StreamEv {
    std::string ev;
    json obj;
};
std::mutex g_strm_mtx;
std::deque<StreamEv> g_strm_q;
std::atomic<long> g_strm_pid{0};
std::atomic<bool> g_stream_running{false};  // true while a stream worker is alive (submit gate + footer)

void push_stream_event(const std::string& ev, const json& obj) {
    std::lock_guard<std::mutex> lk(g_strm_mtx);
    g_strm_q.push_back(StreamEv{ev, obj});
}

// AI session-title generation: a background thread asks the model for a short
// title; the main loop applies it when ready (epoch guards against /new races).
std::mutex g_title_mtx;
std::string g_title_result;
uint64_t g_title_epoch = 0;  // guarded by g_title_mtx
bool g_title_ready = false;
std::atomic<uint64_t> g_session_epoch{0};  // bumped on /new; stale titles are dropped
std::atomic<uint64_t> g_title_req_epoch{~0ull};  // epoch a title was already requested for
std::thread g_title_thread;                // joined before exit (dtor would terminate)

std::string trim(std::string s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// Session title from the first prompt: single line, word-boundary truncated.
std::string session_title(const std::string& raw) {
    std::string t;
    for (char ch : raw) {
        const unsigned char b = static_cast<unsigned char>(ch);
        const bool sp = b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f';
        if (sp) {
            if (!t.empty() && t.back() != ' ') t += ' ';
        } else {
            t += ch;
        }
    }
    while (!t.empty() && t.back() == ' ') t.pop_back();
    std::size_t chars = 0;
    for (char c : t)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++chars;
    if (chars > 40) {
        std::size_t cut = t.rfind(' ', 38);
        if (cut != std::string::npos && cut >= 16) {
            t = t.substr(0, cut);
        } else {
            std::size_t n = 38;
            while (n > 0 && ((static_cast<unsigned char>(t[n]) & 0xC0) == 0x80)) --n;
            t = t.substr(0, n);
        }
        t += "…";
    }
    return t;
}

std::string home_dir() {
    const char* h = std::getenv("HOME");
    return h ? h : ".";
}

// Session storage dir; SOPHIA_SESSIONS_DIR overrides it (used by tests to isolate).
std::string sessions_dir() {
    const char* d = std::getenv("SOPHIA_SESSIONS_DIR");
    if (d && *d) return d;
    return home_dir() + "/.local/share/sophia-code/sessions";
}

struct Config {
    std::string url = "http://127.0.0.1:8003";
    std::string model;
};

Config load_config() {
    Config c;
    const std::string path = home_dir() + "/.config/sophia-code/config.json";
    std::ifstream f(path);
    if (!f) return c;
    json j;
    try {
        f >> j;
    } catch (...) {
        return c;
    }
    if (!j.is_object()) return c;
    if (j.contains("url") && j["url"].is_string()) c.url = j["url"].get<std::string>();
    if (j.contains("model") && j["model"].is_string()) c.model = j["model"].get<std::string>();
    if (const char* env = std::getenv("SOPHIA_URL"); env && *env) c.url = env;
    return c;
}

void save_config(const Config& c) {
    const std::string path = home_dir() + "/.config/sophia-code/config.json";
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream f(path);
    if (f) f << json{{"url", c.url}, {"model", c.model}}.dump(2);
}

struct Proc {
    pid_t pid = -1;
    FILE* fp = nullptr;
    std::string body_path;
};

Proc spawn_curl(const std::string& url, const std::string& body, bool stream, int max_time = 0) {
    Proc p;
    char tpl[] = "/tmp/sophia-code-XXXXXX";
    const int fd = mkstemp(tpl);
    if (fd < 0) return p;
    p.body_path = tpl;
    if (write(fd, body.data(), body.size()) < 0) {
        close(fd);
        unlink(tpl);
        return p;
    }
    close(fd);
    int pfd[2];
    if (pipe(pfd) != 0) {
        unlink(tpl);
        return p;
    }
    p.pid = fork();
    if (p.pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        unlink(tpl);
        return p;
    }
    if (p.pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        const std::string at = "@" + p.body_path;
        const std::string mt = max_time > 0 ? std::to_string(max_time) : (stream ? std::string("600") : "120");
        execlp("curl", "curl", "-sN", "--connect-timeout", "5", "-m",
               mt.c_str(), "-H", "Content-Type: application/json",
               "--data-binary", at.c_str(), url.c_str(), (char*)nullptr);
        _exit(127);
    }
    close(pfd[1]);
    p.fp = fdopen(pfd[0], "r");
    return p;
}

void reap(Proc& p) {
    if (p.fp) fclose(p.fp);
    if (p.pid > 0) {
        kill(p.pid, 15);
        int st = 0;
        for (int i = 0; i < 20 && waitpid(p.pid, &st, WNOHANG) == 0; ++i) usleep(50000);
        kill(p.pid, 9);
        waitpid(p.pid, &st, WNOHANG);
    }
    if (!p.body_path.empty()) unlink(p.body_path.c_str());
    p = Proc{};
}

void stream_sse(Proc& p, const std::function<void(const std::string&, const json&)>& on) {
    char buf[65536];
    std::string event = "message";
    std::string data;
    const bool dbg = std::getenv("SOPHIA_CODE_DEBUG") != nullptr;
    long lines = 0;
    auto flush = [&]() {
        if (data.empty()) {
            event = "message";
            return;
        }
        json j;
        try {
            j = json::parse(data);
        } catch (...) {
            data.clear();
            event = "message";
            return;
        }
        on(event, j);
        data.clear();
        event = "message";
    };
    while (!g_cancel.load() && fgets(buf, sizeof(buf), p.fp)) {
        ++lines;
        if (dbg) fputs(buf, stderr);
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.empty() || line.back() == '\r'))
            line.pop_back();
        if (line.empty()) {
            flush();
            continue;
        }
        if (line.rfind("event:", 0) == 0) {
            event = trim(line.substr(6));
        } else if (line.rfind("data:", 0) == 0) {
            std::string d = trim(line.substr(5));
            if (!data.empty()) data += '\n';
            data += d;
        }
    }
    flush();
    if (dbg) fprintf(stderr, "[sophia-code] stream_sse: %ld lines\n", lines);
}

std::string fetch_text(const std::string& url) {
    std::string out;
    const std::string cmd = "curl -s -m 10 '" + url + "'";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return {};
    char buf[16384];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
    pclose(p);
    return out;
}

bool chat_stream(const Config& cfg, const json& body,
                 const std::function<void(const std::string&, const json&)>& on) {
    Proc p = spawn_curl(cfg.url + "/v1/chat/completions", body.dump(), true);
    if (!p.fp) return false;
    g_strm_pid.store(p.pid);
    stream_sse(p, on);
    const bool cancelled = g_cancel.load();
    reap(p);
    g_strm_pid.store(0);
    g_cancel.store(false);
    return !cancelled;
}

bool agent_stream(const Config& cfg, const std::string& task, const std::string& workspace,
                  const std::function<void(const std::string&, const json&)>& on,
                  const std::vector<json>& history = {},
                  int session = 0, const std::string& session_tag = "") {
    json body = {{"task", task}, {"workspace", workspace}, {"max_turns", 16}};
    if (!history.empty()) body["history"] = history;
    if (session > 0) {
        body["session"] = session;
        if (!session_tag.empty()) body["session_tag"] = session_tag;
    }
    Proc p = spawn_curl(cfg.url + "/v1/agent", body.dump(), true);
    if (!p.fp) return false;
    g_strm_pid.store(p.pid);
    stream_sse(p, on);
    const bool cancelled = g_cancel.load();
    reap(p);
    g_strm_pid.store(0);
    g_cancel.store(false);
    return !cancelled;
}

constexpr std::size_t k_mention_cap = 64 * 1024;
constexpr std::size_t k_add_file_cap = 8 * 1024;
constexpr std::size_t k_add_total_cap = 256 * 1024;
constexpr std::size_t k_add_entries_cap = 400;

std::string read_capped(const std::string& path, std::size_t cap) {
    std::ifstream f(path, std::ios::binary);
    std::string out;
    char buf[8192];
    std::size_t n = 0;
    while (out.size() < cap && (n = f.readsome(buf, sizeof(buf))) > 0) out.append(buf, n);
    return out;
}

std::string expand_mentions(const std::string& input) {
    std::string out = input;
    std::istringstream is(input);
    std::string tok;
    while (is >> tok) {
        if (tok.size() < 2 || tok[0] != '@') continue;
        std::string p = tok.substr(1);
        if (p == "~" || p.rfind("~/", 0) == 0) {
            const char* h = std::getenv("HOME");
            if (h) p = std::string(h) + p.substr(1);
        }
        std::error_code ec;
        if (std::filesystem::is_directory(p, ec)) {
            std::string block = "\n\n<" + p + ">\n```\n";
            int entries = 0;
            try {
                for (const auto& e : std::filesystem::directory_iterator(p, ec)) {
                    if (++entries > 200) {
                        block += "...[truncated]\n";
                        break;
                    }
                    block += e.path().filename().string() + (e.is_directory() ? "/" : "") + "\n";
                }
            } catch (...) {
            }
            out += block + "```\n";
            continue;
        }
        if (!std::filesystem::exists(p, ec)) {
            fprintf(stderr, "sophia: @mention not found: %s\n", p.c_str());
            continue;
        }
        out += "\n\n<" + p + ">\n```\n" + read_capped(p, k_mention_cap) + "```\n";
    }
    return out;
}

void add_path(const std::string& path, std::string& block, std::size_t& total, int depth) {
    if (total >= k_add_total_cap || depth > 6) return;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        block += "## " + path + "\n";
        int entries = 0;
        try {
            for (const auto& e : std::filesystem::directory_iterator(path, ec)) {
                if (++entries > k_add_entries_cap) {
                    block += "...[truncated]\n";
                    break;
                }
                add_path(e.path().string(), block, total, depth + 1);
            }
        } catch (...) {
        }
        return;
    }
    if (!std::filesystem::exists(path, ec)) return;
    const std::string content = read_capped(path, k_add_file_cap);
    block += "<" + path + ">\n```\n" + content + "```\n";
    total += content.size();
}

std::string latest_session() {
    std::string picked;
    std::filesystem::file_time_type best{};
    bool have = false;
    std::error_code ec;
    for (const auto& e :
         std::filesystem::directory_iterator(sessions_dir(), ec)) {
        if (e.path().extension() != ".json") continue;
        const auto t = e.last_write_time(ec);
        if (ec) continue;
        if (!have || t > best) {
            have = true;
            best = t;
            picked = e.path().string();
        }
    }
    return picked;
}

bool g_color = false;

std::string md_dim(const std::string& s) { return g_color ? "\033[2m" + s + "\033[0m" : s; }
std::string md_bold(const std::string& s) { return g_color ? "\033[1m" + s + "\033[0m" : s; }
std::string md_ital(const std::string& s) { return g_color ? "\033[3m" + s + "\033[0m" : s; }
// opencode markdown theme: blockQuote + emphasis are yellow (#e5c07b)
std::string md_yellow(const std::string& s) { return g_color ? "\033[38;2;229;192;123m" + s + "\033[0m" : s; }
std::string md_emph(const std::string& s) { return g_color ? "\033[3;38;2;229;192;123m" + s + "\033[0m" : s; }
// opencode markdown theme (theme/assets/v2/opencode.json "markdown")
std::string md_heading(const std::string& s) { return g_color ? "\033[1;38;2;157;124;216m" + s + "\033[0m" : s; }
std::string md_strong(const std::string& s) { return g_color ? "\033[1;38;2;245;167;66m" + s + "\033[0m" : s; }
std::string md_code(const std::string& s) { return g_color ? "\033[38;2;127;216;143m" + s + "\033[0m" : s; }
std::string md_bullet(const std::string& s) { return g_color ? "\033[38;2;250;178;131m" + s + "\033[0m" : s; }
std::string md_enum(const std::string& s) { return g_color ? "\033[38;2;86;182;194m" + s + "\033[0m" : s; }
std::string md_link(const std::string& s) { return g_color ? "\033[38;2;86;182;194m" + s + "\033[0m" : s; }
// diff view: added lines green, removed red (opencode diff palette, sophia hues)
std::string md_diff_add(const std::string& s) { return g_color ? "\033[38;2;127;216;143m" + s + "\033[0m" : s; }
std::string md_diff_del(const std::string& s) { return g_color ? "\033[38;2;224;108;117m" + s + "\033[0m" : s; }

// ── LaTeX → Unicode (terminal math) ────────────────────────────────────────
// Terminals cannot render KaTeX/LaTeX, so convert the notation models actually
// emit (calculus / analysis) to Unicode: Greek letters, ∫ ∑ ∂ ∇ ∞, fractions,
// roots, super/subscripts, relations and arrows. Best-effort, not exhaustive —
// anything unmapped is passed through minus its backslash.
namespace ltx {

inline const char* sup_ch(char c) {
    switch (c) {
        case '0': return "⁰"; case '1': return "¹"; case '2': return "²";
        case '3': return "³"; case '4': return "⁴"; case '5': return "⁵";
        case '6': return "⁶"; case '7': return "⁷"; case '8': return "⁸";
        case '9': return "⁹";
        case '+': return "⁺"; case '-': return "⁻"; case '=': return "⁼";
        case '(': return "⁽"; case ')': return "⁾";
        case 'n': return "ⁿ"; case 'i': return "ⁱ"; case 'x': return "ˣ";
        case 't': return "ᵗ"; case 'a': return "ᵃ"; case 'k': return "ᵏ";
        case 'm': return "ᵐ"; case 's': return "ˢ"; case 'p': return "ᵖ";
        default: return nullptr;
    }
}

inline const char* sub_ch(char c) {
    switch (c) {
        case '0': return "₀"; case '1': return "₁"; case '2': return "₂";
        case '3': return "₃"; case '4': return "₄"; case '5': return "₅";
        case '6': return "₆"; case '7': return "₇"; case '8': return "₈";
        case '9': return "₉";
        case '+': return "₊"; case '-': return "₋"; case '=': return "₌";
        case '(': return "₍"; case ')': return "₎";
        case 'a': return "ₐ"; case 'e': return "ₑ"; case 'o': return "ₒ";
        case 'x': return "ₓ"; case 'h': return "ₕ"; case 'k': return "ₖ";
        case 'l': return "ₗ"; case 'm': return "ₘ"; case 'n': return "ₙ";
        case 'p': return "ₚ"; case 's': return "ₛ"; case 't': return "ₜ";
        case 'i': return "ᵢ"; case 'j': return "ⱼ";
        default: return nullptr;
    }
}

inline const std::map<std::string, std::string>& symbols() {
    static const std::map<std::string, std::string> m = {
        // Greek (lowercase)
        {"alpha", "α"}, {"beta", "β"}, {"gamma", "γ"}, {"delta", "δ"},
        {"epsilon", "ε"}, {"varepsilon", "ε"}, {"varepsilon", "ε"}, {"zeta", "ζ"},
        {"eta", "η"}, {"theta", "θ"}, {"vartheta", "θ"}, {"vartheta", "ϑ"},
        {"iota", "ι"}, {"kappa", "κ"}, {"lambda", "λ"}, {"lamda", "λ"},
        {"mu", "μ"}, {"nu", "ν"}, {"xi", "ξ"}, {"xi", "ξ"}, {"rho", "ρ"},
        {"varrho", "ρ"}, {"sigma", "σ"}, {"sigma", "σ"}, {"varsigma", "ς"},
        {"tau", "τ"}, {"upsilon", "υ"}, {"phi", "φ"}, {"phi", "ϕ"},
        {"varphi", "φ"}, {"chi", "χ"}, {"chi", "χ"}, {"psi", "ψ"},
        {"omega", "ω"}, {"omega", "ω"},
        // Greek (uppercase)
        {"Gamma", "Γ"}, {"Delta", "Δ"}, {"Theta", "Θ"}, {"Theta", "Θ"},
        {"Lambda", "Λ"}, {"Lambda", "Λ"}, {"Xi", "Ξ"}, {"Pi", "Π"},
        {"Sigma", "Σ"}, {"Upsilon", "Υ"}, {"Upsilon", "Υ"}, {"Phi", "Φ"},
        {"Phi", "Φ"}, {"Psi", "Ψ"}, {"Omega", "Ω"},
        // Calculus / analysis operators
        {"int", "∫"}, {"int", "∫"}, {"iint", "∬"}, {"iint", "∬"},
        {"iiint", "∭"}, {"oint", "∮"}, {"sum", "∑"}, {"prod", "∏"},
        {"partial", "∂"}, {"nabla", "∇"}, {"infty", "∞"},
        // Relations & binary operators
        {"cdot", "⋅"}, {"times", "×"}, {"div", "÷"}, {"pm", "±"},
        {"mp", "∓"}, {"le", "≤"}, {"leq", "≤"}, {"ge", "≥"}, {"geq", "≥"},
        {"ne", "≠"}, {"neq", "≠"}, {"approx", "≈"}, {"equiv", "≡"},
        {"sim", "∼"}, {"simeq", "≃"}, {"propto", "∝"}, {"subset", "⊂"},
        {"subseteq", "⊆"}, {"supset", "⊃"}, {"supseteq", "⊇"},
        {"in", "∈"}, {"notin", "∉"}, {"cup", "∪"}, {"cap", "∩"},
        {"emptyset", "∅"}, {"varnothing", "∅"}, {"varnothing", "∅"},
        {"forall", "∀"}, {"exists", "∃"}, {"angle", "∠"}, {"perp", "⊥"},
        {"parallel", "∥"}, {"mid", "∣"}, {"vdash", "⊢"},
        // Arrows
        {"to", "→"}, {"rightarrow", "→"}, {"to", "→"}, {"leftarrow", "←"},
        {"gets", "←"}, {"Rightarrow", "⇒"}, {"Rightarrow", "⇒"},
        {"implies", "⇒"}, {"Leftarrow", "⇐"}, {"iff", "⇔"},
        {"Leftrightarrow", "⇔"}, {"leftrightarrow", "↔"},
        {"mapsto", "↦"}, {"uparrow", "↑"}, {"downarrow", "↓"},
        // Misc
        {"ldots", "…"}, {"dots", "…"}, {"dots", "…"}, {"cdots", "⋯"},
        {"vdots", "⋮"}, {"ddots", "⋱"}, {"prime", "′"}, {"deg", "°"},
        {"aleph", "ℵ"}, {"ell", "ℓ"}, {"hbar", "ℏ"}, {"Re", "ℜ"}, {"Im", "ℑ"},
    };
    return m;
}

inline bool simple_term(const std::string& x) {
    if (x.empty()) return false;
    for (char ch : x)
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')))
            return false;
    return true;
}

std::string to_unicode(const std::string& s);

// Read a {…} group (or a single token) starting at p; advance p past it.
inline std::string read_group(const std::string& s, std::size_t& p) {
    const std::size_t n = s.size();
    if (p >= n) return "";
    if (s[p] != '{') { std::string g(1, s[p]); ++p; return g; }
    ++p;
    std::string g;
    int depth = 1;
    while (p < n) {
        const char c = s[p];
        if (c == '{') { ++depth; g += c; }
        else if (c == '}') { if (--depth == 0) { ++p; break; } g += c; }
        else g += c;
        ++p;
    }
    return g;
}

inline std::string sup_string(const std::string& g) {
    std::string out;
    for (char c : g) {
        const char* u = sup_ch(c);
        if (u) out += u;
        else out += c;
    }
    return out;
}

inline std::string to_unicode(const std::string& s) {
    std::string out;
    const std::size_t n = s.size();
    std::size_t i = 0;
    while (i < n) {
        const char c = s[i];
        if (c == '\\') {
            std::size_t j = i + 1;
            if (j < n && (s[j] == '\\' || s[j] == '{' || s[j] == '}' || s[j] == '%' ||
                          s[j] == '$' || s[j] == '#' || s[j] == '&')) {
                out += s[j];
                i = j + 1;
                continue;
            }
            std::string cmd;
            while (j < n && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') ||
                             (s[j] >= '0' && s[j] <= '9')))
                cmd += s[j], ++j;
            if (cmd.empty()) {  // \, \; \, \  \! … spacing / punctuation
                if (j < n && (s[j] == ',' || s[j] == ';' || s[j] == ':' || s[j] == ' '))
                    out += ' ';
                i = (j < n) ? j + 1 : j;
                continue;
            }
            while (j < n && s[j] == ' ') ++j;
            if (cmd == "frac" || cmd == "frac" || cmd == "dfrac" || cmd == "tfrac") {
                const std::string num = to_unicode(read_group(s, j));
                const std::string den = to_unicode(read_group(s, j));
                if (simple_term(num) && simple_term(den)) out += num + "/" + den;
                else out += "(" + num + ")/(" + den + ")";
            } else if (cmd == "sqrt") {
                std::string root;
                if (j < n && s[j] == '[') {
                    ++j;
                    while (j < n && s[j] != ']') root += s[j++];
                    if (j < n) ++j;
                    out += sup_string(root);  // ⁿ√ …
                }
                const std::string rad = to_unicode(read_group(s, j));
                if (rad.size() == 1) out += "√" + rad;
                else out += "√(" + rad + ")";
            } else if (cmd == "text" || cmd == "text" || cmd == "mathrm" ||
                       cmd == "mathit" || cmd == "operatorname") {
                out += read_group(s, j);
            } else if (cmd == "left" || cmd == "right") {
                if (j < n && s[j] == '.') ++j;  // \left. / \right. → nothing
            } else if (cmd == "begin" || cmd == "end") {
                read_group(s, j);  // drop \begin{env} / \end{…}
            } else {
                const auto& tbl = symbols();
                auto it = tbl.find(cmd);
                out += (it != tbl.end()) ? it->second : cmd;  // unknown: drop backslash
            }
            i = j;
            continue;
        }
        if (c == '^' || c == '_') {
            const bool up = (c == '^');
            ++i;
            const std::string g = read_group(s, i);
            std::string conv;
            for (char ch : g) {
                const char* u = up ? sup_ch(ch) : sub_ch(ch);
                if (u) conv += u;
                else conv += ch;
            }
            out += conv;
            continue;
        }
        out += c;
        ++i;
    }
    return out;
}

}  // namespace ltx

// Render a LaTeX math span as Unicode, tinted so it reads as math.
std::string md_math(const std::string& latex) {
    const std::string u = ltx::to_unicode(latex);
    if (u.empty()) return u;
    return g_color ? "\033[38;2;97;175;239m" + u + "\033[0m" : u;
}

std::string md_inline(const std::string& s) {
    std::string out;
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '`') {
            const std::size_t j = s.find('`', i + 1);
            if (j != std::string::npos) {
                out += md_code(s.substr(i + 1, j - i - 1));
                i = j + 1;
                continue;
            }
        } else if (c == '*' && i + 1 < s.size() && s[i + 1] == '*') {
            const std::size_t j = s.find("**", i + 2);
            if (j != std::string::npos) {
                out += md_strong(s.substr(i + 2, j - i - 2));
                i = j + 2;
                continue;
            }
        } else if (c == '*') {
            const std::size_t j = s.find('*', i + 1);
            if (j != std::string::npos) {
                out += md_emph(s.substr(i + 1, j - i - 1));
                i = j + 1;
                continue;
            }
        } else if (c == '[') {
            const std::size_t rb = s.find(']', i + 1);
            if (rb != std::string::npos && rb + 1 < s.size() && s[rb + 1] == '(') {
                const std::size_t lp = s.find(')', rb + 2);
                if (lp != std::string::npos) {
                    out += md_link(s.substr(i + 1, rb - i - 1));
                    i = lp + 1;
                    continue;
                }
            }
        } else if (c == '$') {
            // math: $$…$$ (display) or $…$ (inline) → Unicode
            if (i + 1 < s.size() && s[i + 1] == '$') {
                const std::size_t j = s.find("$$", i + 2);
                if (j != std::string::npos) {
                    out += md_math(s.substr(i + 2, j - i - 2));
                    i = j + 2;
                    continue;
                }
            } else {
                const std::size_t j = s.find('$', i + 1);
                if (j != std::string::npos) {
                    out += md_math(s.substr(i + 1, j - i - 1));
                    i = j + 1;
                    continue;
                }
            }
        } else if (c == '\\' && i + 1 < s.size() &&
                   (s[i + 1] == '(' || s[i + 1] == '[')) {
            // \(…\) or \[…\] math
            const char cl = (s[i + 1] == '(') ? ')' : ']';
            const std::size_t j = s.find(cl, i + 2);
            if (j != std::string::npos) {
                out += md_math(s.substr(i + 2, j - i - 2));
                i = j + 1;
                continue;
            }
        }
        out += c;
        ++i;
    }
    return out;
}

struct MdStream {
    bool fence = false;
    std::string buf;
    void feed(const std::string& piece, std::string& out) {
        for (const char c : piece) {
            if (c == '\n') flush(out);
            else buf += c;
        }
    }
    void flush(std::string& out) {
        if (buf.empty()) return;
        if (buf.rfind("```", 0) == 0) {
            fence = !fence;
            out += md_dim(buf) + "\n";
        } else if (fence) {
            out += md_dim(buf) + "\n";
        } else if (buf[0] == '#') {
            std::size_t h = 0;
            while (h < buf.size() && buf[h] == '#' && h < 6) ++h;
            while (h < buf.size() && buf[h] == ' ') ++h;
            out += md_heading(buf.substr(h)) + "\n";
        } else if (buf.rfind("> ", 0) == 0) {
            out += md_yellow(buf) + "\n";
        } else {
            out += md_inline(buf) + "\n";
        }
        buf.clear();
    }
    void finish(std::string& out) {
        if (!buf.empty()) {
            out += md_inline(buf) + "\n";
            buf.clear();
        }
    }
};

bool chat_oneshot(const Config& cfg, const json& body, std::string& answer, int max_time = 0) {
    Proc p = spawn_curl(cfg.url + "/v1/chat/completions", body.dump(), false, max_time);
    if (!p.fp) return false;
    std::string raw;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p.fp)) > 0) raw.append(buf, n);
    fclose(p.fp);
    p.fp = nullptr;
    reap(p);
    json j;
    try {
        j = json::parse(raw);
    } catch (...) {
        return false;
    }
    const json choices = j.value("choices", json::array());
    if (!choices.is_array() || choices.empty()) return false;
    answer = choices[0].value("message", json::object()).value("content", std::string());
    return !answer.empty();
}

// Ask the model for a concise session title on a background thread. The result
// (or a truncated-message fallback if the model call fails) is published under
// g_title_mtx for the main loop to apply; the epoch tag lets the loop drop it if
// the user started a new session meanwhile.
void request_ai_title(const Config& cfg, std::string first_msg, uint64_t epoch) {
    if (g_title_thread.joinable()) g_title_thread.join();  // serialize title requests
    g_title_thread = std::thread([cfg, first_msg = std::move(first_msg), epoch]() {
        std::string msg = first_msg;  // captured copy is const; truncate a local
        if (msg.size() > 600) msg.resize(600);
        const json body = {
            {"messages", json::array({
                json{{"role", "system"},
                     {"content",
                      "You write concise chat-session titles. Reply with ONLY the title: "
                      "2 to 6 words, title case, no quotes, no trailing period."}},
                json{{"role", "user"},
                     {"content",
                      "Give a short title for a conversation that begins with this message:\n\n" +
                          first_msg}},
            })},
            {"stream", false},
            {"max_tokens", 24},
            {"temperature", 0.2},
        };
        std::string answer;
        std::string result;
        if (chat_oneshot(cfg, body, answer, 20)) {
            // first line, trimmed
            const std::size_t nl = answer.find('\n');
            std::string line = (nl == std::string::npos) ? answer : answer.substr(0, nl);
            const auto is_sp = [](char c) {
                return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f';
            };
            std::size_t b = 0;
            while (b < line.size() && is_sp(line[b])) ++b;
            std::size_t e = line.size();
            while (e > b && is_sp(line[e - 1])) --e;
            line = line.substr(b, e - b);
            // strip wrapping quotes
            if (line.size() >= 2 && ((line.front() == '"' && line.back() == '"') ||
                                     (line.front() == '\'' && line.back() == '\'')))
                line = line.substr(1, line.size() - 2);
            // strip a leading "Title:" label some models add
            if (line.size() > 6 && (line.compare(0, 6, "Title:") == 0 ||
                                    line.compare(0, 6, "TITLE:") == 0)) {
                line = line.substr(6);
                std::size_t s2 = 0;
                while (s2 < line.size() && is_sp(line[s2])) ++s2;
                line = line.substr(s2);
            }
            if (!line.empty() && line.size() <= 60) result = line;
        }
        if (result.empty()) result = session_title(first_msg);  // fallback keeps the bar meaningful
        std::lock_guard<std::mutex> lk(g_title_mtx);
        g_title_result = result;
        g_title_epoch = epoch;
        g_title_ready = true;
    });
}

void print_banner(const Config& cfg) {
    printf("sophia code (sophiacode) — %s\n", cfg.url.c_str());
    printf("type /help for commands, /exit to quit\n\n");
}
void print_help() {
    puts("/help              this text");
    puts("/exit, /quit       leave the REPL");
    puts("/clear             drop conversation history");
    puts("/model <name>      switch model (empty = server default)");
    puts("/models            list models from the server");
    puts("/status            server stats (model, ctx, queue)");
    puts("/agent [on|off]    tool-using agent mode (server-side loop)");
    puts("/compact           summarize history into a recap message");
    puts("/skills            list skills loaded from skill dirs");
    puts("/save [path]       write session JSON (default: sessions dir)");
}

int repl(const Config& cfg, const std::string& resume_path) {
    Config c = cfg;
    std::vector<json> history;
    std::vector<std::string> contexts;
    bool agent_mode = false;
    print_banner(c);
    if (!resume_path.empty()) {
        std::ifstream f(resume_path);
        json j;
        if (f && (f >> j) && j.is_object() && j.contains("messages") && j["messages"].is_array()) {
            history = j["messages"].get<std::vector<json>>();
            printf("resumed %zu messages from %s\n", history.size(), resume_path.c_str());
        } else {
            printf("could not resume %s\n", resume_path.c_str());
        }
    }
    char line_buf[8192];
    while (true) {
        fputs(agent_mode ? "sophia(agent)> " : "sophia> ", stdout);
        fflush(stdout);
        if (!fgets(line_buf, sizeof(line_buf), stdin)) break;
        const std::string input = trim(line_buf);
        if (input.empty()) continue;
        if (input[0] == '/') {
            const std::string cmd = trim(input.substr(1));
            const std::size_t sp = cmd.find(' ');
            const std::string name = sp == std::string::npos ? cmd : cmd.substr(0, sp);
            const std::string arg = sp == std::string::npos ? "" : trim(cmd.substr(sp + 1));
            if (name == "exit" || name == "quit" || name == "q") break;
            if (name == "help") print_help();
            else if (name == "clear") { history.clear(); contexts.clear(); puts("history and context cleared"); }
            else if (name == "model") { c.model = arg; save_config(c); printf("model: %s\n", arg.empty() ? "(server default)" : arg.c_str()); }
            else if (name == "models") {
                const json j = json::parse(fetch_text(c.url + "/v1/models"), nullptr, false);
                if (j.is_discarded()) { puts("could not reach server"); continue; }
                for (const json& m : j.value("data", json::array()))
                    printf("  %s\n", m.value("id", "?").c_str());
            } else if (name == "status") {
                const json j = json::parse(fetch_text(c.url + "/v1/stats"), nullptr, false);
                if (j.is_discarded()) { puts("could not reach server"); continue; }
                printf("  model: %s\n  ctx: %s / %s\n  queue: %s run / %s wait\n",
                       j.value("model", "?").c_str(),
                       std::to_string(j.value("kv", json::object()).value("used_tokens", 0)).c_str(),
                       std::to_string(j.value("kv", json::object()).value("max_tokens", 0)).c_str(),
                       std::to_string(j.value("queue", json::object()).value("running", 0)).c_str(),
                       std::to_string(j.value("queue", json::object()).value("waiting", 0)).c_str());
            } else if (name == "agent") {
                if (arg == "on") agent_mode = true;
                else if (arg == "off") agent_mode = false;
                else agent_mode = !agent_mode;
                printf("agent mode: %s\n", agent_mode ? "on" : "off");
            } else if (name == "save") {
                const std::string dir = sessions_dir();
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                const std::string path = arg.empty()
                    ? dir + "/" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json"
                    : arg;
                std::ofstream f(path);
                if (f) f << json{{"url", c.url}, {"messages", history}}.dump(2);
                if (f) printf("saved %s\n", path.c_str());
                else printf("could not write %s\n", path.c_str());
            } else if (name == "add") {
                std::string block;
                std::size_t total = 0;
                add_path(arg, block, total, 0);
                if (total > 0) {
                    contexts.push_back(block);
                    printf("added context from %s (%zu bytes)\n", arg.c_str(), total);
                } else {
                    printf("nothing added for %s\n", arg.c_str());
                }
            } else if (name == "skills") {
                const auto found = seppia::skills::load_skills(
                    seppia::skills::default_dirs(std::filesystem::current_path()));
                if (found.empty()) {
                    puts("no skills found");
                } else {
                    for (const auto& s : found)
                        printf("  %-28s %s\n", s.name.c_str(), s.description.c_str());
                }
            } else if (name == "compact") {
                if (history.empty()) {
                    puts("nothing to compact");
                } else {
                    std::string transcript;
                    for (const json& m : history) {
                        transcript += m.value("role", "?") + ": " + m.value("content", std::string()) + "\n";
                    }
                    const json cbody = {{"messages",
                                         {json{{"role", "user"},
                                               {"content",
                                                "Summarize this conversation for continuation. "
                                                "Keep goals, decisions, file paths, and open questions. "
                                                "Conversation:\n" + transcript}}}},
                                        {"stream", false}};
                    std::string recap;
                    const std::size_t before = history.size();
                    if (chat_oneshot(c, cbody, recap) && !recap.empty()) {
                        history = {json{{"role", "system"}, {"content", "[compact recap]\n" + recap}}};
                        printf("compacted %zu messages into a recap\n", before);
                    } else {
                        puts("compaction failed");
                    }
                }
            } else {
                printf("unknown command: /%s (try /help)\n", name.c_str());
            }
            continue;
        }

        const std::string expanded = expand_mentions(input);
        if (agent_mode) {
            std::string answer;
            MdStream md;
            std::string rendered;
            const bool ok = agent_stream(c, expanded, std::filesystem::current_path().string(),
                [&](const std::string& event, const json& obj) {
                    if (event == "delta") {
                        const std::string piece = obj.value("content", std::string());
                        answer += piece;
                        md.feed(piece, rendered);
                        if (!rendered.empty()) {
                            fputs(rendered.c_str(), stdout);
                            rendered.clear();
                            fflush(stdout);
                        }
                    } else if (event == "tool_call") {
                        printf("\n  \033[2m• %s %s\033[0m\n",
                               obj.value("name", "?").c_str(),
                               obj.value("arguments", std::string()).c_str());
                    } else if (event == "tool_result") {
                        std::string out = obj.value("output", std::string());
                        const std::size_t nl = out.find('\n');
                        if (nl != std::string::npos) out = out.substr(0, nl) + " …";
                        printf("  \033[2m%s %s\033[0m\n",
                               obj.value("ok", false) ? "✓" : "✗", out.c_str());
                    } else if (event == "error") {
                        printf("\n  error: %s\n", obj.value("message", "?").c_str());
                    }
                });
            md.finish(rendered);
            if (!rendered.empty()) {
                fputs(rendered.c_str(), stdout);
                rendered.clear();
            }
            if (!ok) puts("\n  (interrupted)");
            else if (!answer.empty()) puts("");
            continue;
        }

        history.push_back({{"role", "user"}, {"content", expanded}});
        json msgs = json::array();
        if (!contexts.empty()) {
            std::string sys;
            for (const std::string& b : contexts) {
                if (!sys.empty()) sys += "\n\n";
                sys += b;
            }
            msgs.push_back({{"role", "system"}, {"content", sys}});
        }
        for (const json& m : history) msgs.push_back(m);
        json body = {{"messages", msgs}, {"stream", true}};
        if (!c.model.empty()) body["model"] = c.model;
        std::string answer;
        MdStream md;
        std::string rendered;
        const bool ok = chat_stream(c, body, [&](const std::string&, const json& obj) {
            const json choices = obj.value("choices", json::array());
            if (!choices.is_array() || choices.empty()) return;
            const std::string piece = choices[0].value("delta", json::object()).value("content", std::string());
            if (!piece.empty()) {
                answer += piece;
                md.feed(piece, rendered);
                if (!rendered.empty()) {
                    fputs(rendered.c_str(), stdout);
                    rendered.clear();
                    fflush(stdout);
                }
            }
        });
        md.finish(rendered);
        if (!rendered.empty()) {
            fputs(rendered.c_str(), stdout);
            rendered.clear();
        }
        if (!ok) puts("\n  (interrupted)");
        else puts("");
        if (!answer.empty()) history.push_back({{"role", "assistant"}, {"content", answer}});
    }
    return 0;
}

int headless(const Config& cfg, const std::string& prompt_in) {
    const std::string prompt = expand_mentions(prompt_in);
    json body = {{"messages", {json{{"role", "user"}, {"content", prompt}}}}, {"stream", true}};
    if (!cfg.model.empty()) body["model"] = cfg.model;
    std::string answer;
    const bool ok = chat_stream(cfg, body, [&](const std::string&, const json& obj) {
        const json choices = obj.value("choices", json::array());
        if (!choices.is_array() || choices.empty()) return;
        const std::string piece = choices[0].value("delta", json::object()).value("content", std::string());
        answer += piece;
    });
    MdStream md;
    std::string rendered;
    md.feed(answer, rendered);
    md.finish(rendered);
    if (rendered.empty()) rendered = answer;
    fputs(rendered.c_str(), stdout);
    if (!rendered.empty() && rendered.back() != '\n') fputc('\n', stdout);
    return ok ? 0 : 2;
}

// ─── TUI (opencode-style full-screen interface) ─────────────────────────────
namespace tui {

struct Tty {
    termios old{};
    bool ok = false;
    Tty() {
        if (tcgetattr(STDIN_FILENO, &old) != 0) return;
        termios t = old;
        cfmakeraw(&t);
        t.c_cc[VMIN] = 0;   // poll: return on input or after VTIME
        t.c_cc[VTIME] = 1;  // 100ms tick — keeps the busy spinner animating & Esc standalone
        ok = (tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0);
        if (ok) {
            // alt screen + mouse + kitty keyboard protocol (so Shift+Enter is
            // distinguishable from Enter; decoded in read_key) + bracketed paste
            const char on[] = "\033[?1049h\033[?1000h\033[?1006h\033[?2004h\033[>4u";
            if (write(STDOUT_FILENO, on, sizeof(on) - 1) < 0) {
            }
        }
    }
    ~Tty() {
        if (ok) {
            const char off[] = "\033[?2004l\033[?1000l\033[?1006l\033[?1049l\033[<u";
            if (write(STDOUT_FILENO, off, sizeof(off) - 1) < 0) {
            }
            tcsetattr(STDIN_FILENO, TCSANOW, &old);
        }
    }
};

struct Size {
    int w = 80;
    int h = 24;
};

Size term_size() {
    struct winsize ws {};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0)
        return {(int)ws.ws_col, (int)ws.ws_row};
    return {80, 24};
}

// opencode brand palette (sst/opencode internal/tui/theme/opencode.go, dark mode)
namespace C {
constexpr const char* text = "\033[38;2;224;224;224m";    // #e0e0e0 foreground
constexpr const char* dim = "\033[38;2;106;106;106m";     // #6a6a6a comment/muted
constexpr const char* muted = "\033[38;2;154;160;166m";   // #9aa0a6 readable meta (stats)
constexpr const char* primary = "\033[38;2;250;178;131m"; // #fab283 primary orange
constexpr const char* secondary = "\033[38;2;92;156;245m"; // #5c9cf5 secondary blue
constexpr const char* accent = "\033[38;2;157;124;216m";  // #9d7cd8 accent purple
constexpr const char* red = "\033[38;2;224;108;117m";     // #e06c75 error red
constexpr const char* orange = "\033[38;2;250;178;131m";  // meta = primary
constexpr const char* green = "\033[38;2;127;216;143m";   // #7fd88f success
constexpr const char* blue = "\033[38;2;92;156;245m";     // link/info
constexpr const char* panel = "\033[48;2;37;37;37m";      // #252525 secondary bg
constexpr const char* darker = "\033[48;2;18;18;18m";     // #121212 darker bg
constexpr const char* shadow = "\033[48;2;58;58;56m";     // logo shadow tint (bg)
constexpr const char* shadow_fg = "\033[38;2;58;58;56m";  // logo shadow tint (fg)
constexpr const char* pix_light = "\033[38;2;224;224;224m";
constexpr const char* pix_dark = "\033[38;2;106;106;106m";
constexpr const char* reset = "\033[0m";
}  // namespace C

// uniform 6-wide block glyphs (5 rows), word order s o p h i a c o d e
constexpr const char* k_glyph[10][5] = {
    {"█████ ", "█     ", "█████ ", "    █ ", "█████ "},  // s
    {"█████ ", "█   █ ", "█   █ ", "█   █ ", "█████ "},  // o
    {"█████ ", "█   █ ", "█████ ", "█     ", "█     "},  // p
    {"█   █ ", "█   █ ", "█████ ", "█   █ ", "█   █ "},  // h
    {"  █   ", "      ", "  █   ", "  █   ", "  █   "},  // i
    {"█████ ", "    █ ", "█████ ", "█   █ ", "█████ "},  // a
    {"█████ ", "█     ", "█     ", "█     ", "█████ "},  // c
    {"    █ ", "█████ ", "█   █ ", "█   █ ", "█████ "},  // o
    {"    █ ", "█████ ", "█   █ ", "█   █ ", "█████ "},  // d
    {"█████ ", "█   █ ", "█████ ", "█     ", "█████ "},  // e
};
std::string logo_row(int r) {
    std::string s;
    for (const auto& g : k_glyph) s += g[r];
    return s;
}

struct ToolUse {
    std::string name;
    std::string note;   // short detail (command/path/etc.) shown when the group is expanded
    bool ok = false;
    bool done = false;
};
struct Msg {
    std::string role;  // user | assistant | system | error
    std::string text;
    std::string meta;
    std::string reasoning;      // model thinking/reasoning trail (rendered collapsibly)
    bool think_open = false;    // collapsed by default; expanded by clicking the "Thought" header
    std::vector<ToolUse> tools;   // tool calls this turn (rendered as an activity summary)
    bool tools_open = false;      // activity group expanded?
};

struct State {
    Config cfg;
    std::vector<json> history;
    std::vector<Msg> log;
    std::vector<std::string> contexts;
    std::string input;
    std::size_t caret = 0;
    std::vector<std::string> pastes;  // paste chips: input holds one marker byte per chip
    int scroll = 0;
    bool plan_mode = false;  // Shift+Tab: Build (tools via /v1/agent) <-> Plan (plain chat)
    bool streaming = false;
    std::string title = "New session";
    long ctx_tokens = 0;
    long ctx_max = 1048576;
    std::string branch;
    std::string cwd;
};

// Random 8-hex-char session identifier.
inline std::string gen_id() {
    static std::mt19937_64 rng(std::random_device{}());
    static const char* hex = "0123456789abcdef";
    std::uniform_int_distribution<int> dist(0, 15);
    std::string s;
    for (int i = 0; i < 8; ++i) s += hex[dist(rng)];
    return s;
}

// Short random alphanumeric suffix for a session identity (e.g. "s9" + "k3m9").
inline std::string rand_tag() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char* alnum = "abcdefghijklmnopqrstuvwxyz0123456789";
    std::uniform_int_distribution<int> dist(0, 35);
    std::string s;
    for (int i = 0; i < 4; ++i) s += alnum[dist(rng)];
    return s;
}

// Copy text to the system clipboard. Prefer wl-copy (Wayland-native; works in
// foot and other terminals that don't accept OSC 52), falling back to OSC 52.
inline void copy_to_clipboard(const std::string& text) {
    if (FILE* p = popen("wl-copy", "w")) {
        if (!text.empty()) fwrite(text.data(), 1, text.size(), p);
        fflush(p);
        if (pclose(p) == 0) return;  // wl-copy handled it; else fall through to OSC 52
    }
    // OSC 52 fallback (terminal-native, no external tools)
    static const char* b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string enc;
    for (std::size_t i = 0; i < text.size(); i += 3) {
        const unsigned char a = (unsigned char)text[i];
        const unsigned char b = (i + 1 < text.size()) ? (unsigned char)text[i + 1] : 0;
        const unsigned char c = (i + 2 < text.size()) ? (unsigned char)text[i + 2] : 0;
        enc += b64[a >> 2];
        enc += b64[((a & 3) << 4) | (b >> 4)];
        enc += (i + 1 < text.size()) ? b64[((b & 15) << 2) | (c >> 6)] : '=';
        enc += (i + 2 < text.size()) ? b64[c & 63] : '=';
    }
    const std::string seq = "\033]52;c;" + enc + "\a";
    write(STDOUT_FILENO, seq.data(), seq.size());
}

// Paste from the system clipboard: Wayland first, then X11/other fallbacks.
// Returns the first tool that exits 0; empty string when nothing is available.
inline std::string clipboard_paste() {
    for (const char* tool : {"wl-paste", "xclip -selection clipboard -o",
                             "xsel --clipboard --output", "pbpaste"}) {
        FILE* p = popen(tool, "r");
        if (!p) continue;
        std::string out;
        char buf[4096];
        std::size_t n = 0;
        while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
        const int rc = pclose(p);
        if (rc == 0) return out;
    }
    return std::string();
}

// One tab = one independent conversation. Tabs are switched from the tab bar and
// persisted to tabs.json so they survive restarts.
struct Tab {
    std::string id = gen_id();  // stable session id (target of "Copy session ID")
    std::string title = "New session";
    std::vector<json> history;
    std::vector<Msg> log;
    std::vector<std::string> contexts;
    std::string input;
    std::size_t caret = 0;
    std::vector<std::string> pastes;  // payload of each paste chip marker in `input`
    int scroll = 0;
    bool plan_mode = false;
    long ctx_tokens = 0;
    int session_num = 0;      // persistent session ordinal (drives "Sophia Agent-<dir>-s<N>")
    std::string session_tag;  // short random suffix, stable for this session's lifetime
};

inline json msg_to_json(const Msg& m) {
    json tools = json::array();
    for (const auto& t : m.tools)
        tools.push_back(json{{"name", t.name}, {"note", t.note}, {"ok", t.ok}, {"done", t.done}});
    return json{{"role", m.role}, {"text", m.text}, {"meta", m.meta},
                {"reasoning", m.reasoning}, {"think_open", m.think_open},
                {"tools", tools}, {"tools_open", m.tools_open}};
}
inline Msg msg_from_json(const json& j) {
    Msg m;
    m.role = j.value("role", std::string());
    m.text = j.value("text", std::string());
    m.meta = j.value("meta", std::string());
    m.reasoning = j.value("reasoning", std::string());
    m.think_open = j.value("think_open", false);
    if (j.contains("tools") && j["tools"].is_array())
        for (const auto& tj : j["tools"]) {
            ToolUse t;
            t.name = tj.value("name", std::string());
            t.note = tj.value("note", std::string());
            t.ok = tj.value("ok", false);
            t.done = tj.value("done", false);
            m.tools.push_back(t);
        }
    m.tools_open = j.value("tools_open", false);
    return m;
}
inline json tab_to_json(const Tab& t) {
    json log = json::array();
    for (const auto& m : t.log) log.push_back(msg_to_json(m));
    return json{{"id", t.id}, {"title", t.title}, {"history", t.history}, {"log", log},
                {"contexts", t.contexts}, {"input", t.input}, {"caret", t.caret},
                {"pastes", t.pastes},
                {"scroll", t.scroll}, {"plan_mode", t.plan_mode}, {"ctx_tokens", t.ctx_tokens},
                {"session_num", t.session_num}, {"session_tag", t.session_tag}};
}
inline Tab tab_from_json(const json& j) {
    Tab t;
    t.id = j.value("id", std::string());
    if (t.id.empty()) t.id = gen_id();
    t.title = j.value("title", std::string("New session"));
    if (j.contains("history") && j["history"].is_array())
        t.history = j["history"].get<std::vector<json>>();
    if (j.contains("log") && j["log"].is_array())
        for (const auto& m : j["log"]) t.log.push_back(msg_from_json(m));
    if (j.contains("contexts") && j["contexts"].is_array())
        t.contexts = j["contexts"].get<std::vector<std::string>>();
    t.input = j.value("input", std::string());
    t.caret = j.value("caret", (std::size_t)0);
    if (j.contains("pastes") && j["pastes"].is_array())
        t.pastes = j["pastes"].get<std::vector<std::string>>();
    t.scroll = j.value("scroll", 0);
    t.plan_mode = j.value("plan_mode", false);
    t.ctx_tokens = j.value("ctx_tokens", (long)0);
    t.session_num = j.value("session_num", 0);
    t.session_tag = j.value("session_tag", std::string());
    return t;
}

inline std::string tabs_file() {
    const char* env = std::getenv("SOPHIA_TABS_FILE");
    if (env && *env) return env;
    return home_dir() + "/.local/share/sophia-code/tabs.json";
}
inline std::vector<Tab> load_tabs_json() {
    std::vector<Tab> tabs;
    std::ifstream f(tabs_file());
    if (!f.good()) return tabs;  // no file yet → no tabs
    json j;
    try {
        f >> j;
    } catch (...) {
        return tabs;  // empty/malformed → no tabs
    }
    if (!j.is_object() || !j.contains("tabs") || !j["tabs"].is_array()) return tabs;
    for (const auto& tj : j["tabs"]) tabs.push_back(tab_from_json(tj));
    return tabs;
}
inline int load_tabs_active() {
    std::ifstream f(tabs_file());
    if (!f.good()) return -1;
    json j;
    try {
        f >> j;
    } catch (...) {
        return -1;
    }
    if (!j.is_object()) return -1;
    return j.value("active", -1);
}
inline int load_tabs_seq() {
    std::ifstream f(tabs_file());
    if (!f.good()) return 0;
    json j;
    try {
        f >> j;
    } catch (...) {
        return 0;
    }
    if (!j.is_object()) return 0;
    return j.value("seq", 0);
}
inline void save_tabs_json(const std::vector<Tab>& tabs, int active, int seq) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(tabs_file()).parent_path(), ec);
    json arr = json::array();
    for (const auto& t : tabs) arr.push_back(tab_to_json(t));
    std::ofstream f(tabs_file());
    if (f) f << json{{"active", active}, {"seq", seq}, {"tabs", arr}}.dump(2);
}

std::string fmt_commas(long v) {
    std::string s = std::to_string(v);
    for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(s.begin() + i, ',');
    return s;
}

std::string fmt_short(long v) {
    if (v >= 1000000) {
        char b[32];
        snprintf(b, sizeof(b), "%.1fM", v / 1000000.0);
        return b;
    }
    if (v >= 1000) {
        char b[32];
        snprintf(b, sizeof(b), "%.1fK", v / 1000.0);
        return b;
    }
    return std::to_string(v);
}

std::size_t cells(const std::string& s, std::size_t upto) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < upto && i < s.size(); ++i)
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) ++n;
    return n;
}

// visible width of a string that may contain ANSI escape sequences
std::size_t disp_width(const std::string& s) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
            if (i < s.size()) ++i;
            continue;
        }
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) ++n;
        ++i;
    }
    return n;
}

// truncate plain text to w display columns (1 col per UTF-8 lead byte, matching disp_width);
// ANSI escape sequences are copied through at zero column cost
std::string clip_cols(const std::string& s, std::size_t w) {
    std::string out;
    std::size_t cols = 0;
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            std::size_t j = i + 2;
            while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7E)) ++j;
            if (j < s.size()) ++j;
            out.append(s, i, j - i);
            i = j;
            continue;
        }
        const bool lead = ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80);
        if (lead && cols >= w) break;
        out += s[i];
        if (lead) ++cols;
        ++i;
    }
    return out;
}

// Composer paste chips: a pasted payload never lands in the input as raw text.
// Instead one control byte (1..31, skipping '\n'/'\r' — bytes the composer can
// never receive from the keyboard or a UTF-8 string) indexes the tab's paste
// store. The chip renders as a reverse-video label ([Text] / [~Pasted N lines])
// and expands to the full payload when the prompt is submitted.
inline bool is_paste_marker(unsigned char u) { return u >= 1 && u <= 31 && u != 10 && u != 13; }
inline int paste_slot(unsigned char u) { return (int)u - (u > 9 ? 2 : 1); }
inline unsigned char paste_marker(int slot) { return (unsigned char)(slot < 9 ? slot + 1 : slot + 2); }

inline std::string paste_label(const std::string& text) {
    std::size_t lines = 1;
    for (char c : text) if (c == '\n') ++lines;
    if (lines <= 1) return "[Text]";
    return "[~Pasted " + std::to_string(lines) + " lines]";
}

inline std::string paste_chip(int slot, const std::vector<std::string>& pastes) {
    const std::string label =
        slot >= 0 && slot < (int)pastes.size() ? paste_label(pastes[slot]) : std::string("[Text]");
    return "\033[7m" + label + "\033[0m";
}

inline std::string chips_display(const std::string& s, const std::vector<std::string>& pastes) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const unsigned char u = (unsigned char)c;
        if (is_paste_marker(u)) out += paste_chip(paste_slot(u), pastes);
        else out += c;
    }
    return out;
}

inline std::string expand_pastes(const std::string& s, const std::vector<std::string>& pastes) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const unsigned char u = (unsigned char)c;
        if (is_paste_marker(u)) {
            const int slot = paste_slot(u);
            if (slot >= 0 && slot < (int)pastes.size()) out += pastes[slot];
        } else out += c;
    }
    return out;
}

// horizontal rule of n U+2500 box-drawing characters
std::string hline(int n) {
    std::string s;
    if (n <= 0) return s;
    s.reserve((size_t)n * 3);
    for (int i = 0; i < n; ++i) s += "─";
    return s;
}

std::string strip_md(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    std::size_t i = 0;
    while (i < in.size()) {
        if (in[i] == '*' && i + 1 < in.size() && in[i + 1] == '*') { i += 2; continue; }
        if (in[i] == '`') { ++i; continue; }
        if (out.empty() && in[i] == '#') {
            while (i < in.size() && in[i] == '#') ++i;
            while (i < in.size() && in[i] == ' ') ++i;
            continue;
        }
        out += in[i++];
    }
    return out;
}

std::string color_line(const std::string& line) {
    std::string s = line;
    if (!s.empty() && s[0] == '#') return std::string(C::text) + s + C::reset;
    std::string out;
    std::size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '`') {
            const std::size_t j = s.find('`', i + 1);
            if (j != std::string::npos) {
                out += std::string(C::dim) + s.substr(i + 1, j - i - 1) + C::reset;
                i = j + 1;
                continue;
            }
        }
        if (s[i] == '*' && i + 1 < s.size() && s[i + 1] == '*') {
            const std::size_t j = s.find("**", i + 2);
            if (j != std::string::npos) {
                out += std::string(C::text) + s.substr(i + 2, j - i - 2) + C::reset;
                i = j + 2;
                continue;
            }
        }
        out += s[i++];
    }
    if (!out.empty() && out[0] == '-') out = std::string(C::orange) + "-" + C::reset + out.substr(1);
    return out.empty() ? s : out;
}

// Wrap a string that may contain ANSI escapes to `width` visible columns, breaking
// at spaces. Escape sequences ride along with the text and are not counted.
std::vector<std::string> wrap_ansi(const std::string& s, int width) {
    std::vector<std::string> out;
    if (width < 1) width = 1;
    std::string line;
    int col = 0;
    std::size_t i = 0;
    while (i < s.size()) {
        if (s[i] == ' ') {
            if (!line.empty() && line.back() != ' ') {
                line += ' ';
                ++col;
            }
            while (i < s.size() && s[i] == ' ') ++i;
            continue;
        }
        std::size_t start = i;
        int word_w = 0;
        while (i < s.size() && s[i] != ' ') {
            if (s[i] == '\033') {
                std::size_t j = i;
                if (j + 1 < s.size() && s[j + 1] == '[') {
                    j += 2;
                    while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7E)) ++j;
                    if (j < s.size()) ++j;
                } else {
                    ++j;
                }
                i = j;
            } else {
                word_w += ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) ? 1 : 0;
                ++i;
            }
        }
        std::string word = s.substr(start, i - start);
        if (col > 0 && col + word_w > width) {
            while (!line.empty() && line.back() == ' ') {
                line.pop_back();
                --col;
            }
            out.push_back(line);
            line.clear();
            col = 0;
        }
        line += word;
        col += word_w;
    }
    if (!line.empty()) out.push_back(line);
    if (out.empty()) out.push_back(std::string());
    return out;
}

// Markdown horizontal rule: 3+ of the same -, *, or _ character (spaces allowed).
bool is_hrule(const std::string& s) {
    char c = 0;
    int count = 0;
    for (char ch : s) {
        if (ch == ' ' || ch == '\t') continue;
        if (ch != '-' && ch != '*' && ch != '_') return false;
        if (c == 0) c = ch;
        if (ch != c) return false;
        ++count;
    }
    return count >= 3;
}

// Markdown table delimiter row: | --- | :---: | (dashes/colons, at least one pipe).
bool is_table_sep(const std::string& s) {
    bool dash = false, pipe = false;
    for (char ch : s) {
        if (ch == ' ' || ch == '\t') continue;
        if (ch == '-') dash = true;
        else if (ch == ':') continue;
        else if (ch == '|') pipe = true;
        else return false;
    }
    return dash && pipe;
}

// Split a table row on '|' and trim each cell.
std::vector<std::string> split_row(const std::string& line) {
    std::size_t b = 0, e = line.size();
    while (b < line.size() && line[b] == ' ') ++b;
    while (e > b && line[e - 1] == ' ') --e;
    std::string s = line.substr(b, e - b);
    if (!s.empty() && s.front() == '|') s.erase(s.begin());
    if (!s.empty() && s.back() == '|') s.pop_back();
    std::vector<std::string> cells;
    std::string cur;
    for (char ch : s) {
        if (ch == '|') {
            std::size_t a = 0, z = cur.size();
            while (a < cur.size() && cur[a] == ' ') ++a;
            while (z > a && cur[z - 1] == ' ') --z;
            cells.push_back(cur.substr(a, z - a));
            cur.clear();
        } else {
            cur += ch;
        }
    }
    std::size_t a = 0, z = cur.size();
    while (a < cur.size() && cur[a] == ' ') ++a;
    while (z > a && cur[z - 1] == ' ') --z;
    cells.push_back(cur.substr(a, z - a));
    return cells;
}

// Render parsed table rows (row 0 = header) as aligned, gutter-separated columns.
void render_table(const std::vector<std::vector<std::string>>& rows, int width,
                  std::vector<std::string>& out) {
    if (rows.empty()) return;
    std::size_t ncols = 0;
    for (const auto& r : rows) ncols = std::max(ncols, r.size());
    if (ncols == 0) return;
    std::vector<std::size_t> cw(ncols, 0);
    for (const auto& r : rows)
        for (std::size_t c = 0; c < r.size(); ++c)
            cw[c] = std::max(cw[c], disp_width(r[c]));
    const std::size_t gutters = 2 * (ncols - 1);
    std::size_t total = 0;
    for (auto w : cw) total += w;
    if (ncols > 1 && total + gutters > (std::size_t)width) {
        const std::size_t cap = std::max<std::size_t>(4, ((std::size_t)width - gutters) / ncols);
        for (auto& w : cw) if (w > cap) w = cap;
    }
    std::vector<std::vector<std::string>> styled(rows.size(), std::vector<std::string>(ncols));
    std::vector<std::size_t> fw(ncols, 0);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t c = 0; c < ncols; ++c) {
            if (c < rows[r].size()) {
                std::string cell = clip_cols(rows[r][c], cw[c]);
                cell = (r == 0) ? md_bold(cell) : md_inline(cell);
                styled[r][c] = cell;
            }
            fw[c] = std::max(fw[c], disp_width(styled[r][c]));
        }
    }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::string line;
        for (std::size_t c = 0; c < ncols; ++c) {
            if (c) line += "  ";
            line += styled[r][c];
            if (fw[c] > disp_width(styled[r][c]))
                line += std::string(fw[c] - disp_width(styled[r][c]), ' ');
        }
        out.push_back(line);
        if (r == 0) {
            std::size_t tw = gutters;
            for (auto w : fw) tw += w;
            out.push_back(md_dim(hline((int)tw)));
        }
    }
}

// Line-level LCS diff of `a` -> `b`. Each output line is prefixed with ' '
// (context), '-' (removed), or '+' (added). Falls back to remove-all/add-all
// when the DP table would be too large.
std::vector<std::string> line_diff(const std::string& a, const std::string& b) {
    auto split = [](const std::string& s) {
        std::vector<std::string> v;
        std::string cur;
        for (char c : s) {
            if (c == '\n') { v.push_back(cur); cur.clear(); }
            else cur += c;
        }
        if (!cur.empty() || v.empty()) v.push_back(cur);  // trailing line (no trailing \n)
        return v;
    };
    std::vector<std::string> la = split(a), lb = split(b);
    const std::size_t n = la.size(), m = lb.size();
    std::vector<std::string> out;
    if (n * m > 250000) {  // DP too large; fall back to remove-all/add-all
        for (const auto& l : la) out.push_back("-" + l);
        for (const auto& l : lb) out.push_back("+" + l);
        return out;
    }
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1, 0));
    for (std::size_t i = n; i-- > 0;)
        for (std::size_t j = m; j-- > 0;) {
            if (la[i] == lb[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
            else dp[i][j] = std::max(dp[i + 1][j], dp[i][j + 1]);
        }
    std::size_t i = 0, j = 0;
    while (i < n && j < m) {
        if (la[i] == lb[j]) { out.push_back(" " + la[i]); ++i; ++j; }
        else if (dp[i + 1][j] >= dp[i][j + 1]) { out.push_back("-" + la[i]); ++i; }
        else { out.push_back("+" + lb[j]); ++j; }
    }
    while (i < n) { out.push_back("-" + la[i]); ++i; }
    while (j < m) { out.push_back("+" + lb[j]); ++j; }
    return out;
}

// Unified-diff block for an `edit` tool call; rendered by render_md's ```diff fence.
std::string format_edit_diff(const std::string& path, const std::string& old_str,
                             const std::string& new_str) {
    std::string out = "▸ edit " + path + "\n```diff\n";
    for (const auto& l : line_diff(old_str, new_str)) out += l + "\n";
    out += "```\n";
    return out;
}

// Short human-readable detail for a tool call (shown when an activity group is expanded).
inline std::string tool_note(const json& parsed, const std::string& raw_args) {
    if (parsed.is_object()) {
        for (const char* key : {"command", "path", "file", "pattern", "query", "url"}) {
            const auto it = parsed.find(key);
            if (it != parsed.end() && it->is_string()) {
                std::string s = it->get<std::string>();
                if (s.size() > 60) s = s.substr(0, 60) + "…";
                return s;
            }
        }
    }
    std::string s = raw_args;
    if (s.size() > 60) s = s.substr(0, 60) + "…";
    return s;
}

// Render markdown into ANSI-colored lines wrapped to `width`. Preserves paragraph
// breaks, code fences, headings, lists, blockquotes, and inline bold/italic/code.
std::vector<std::string> render_md(const std::string& text, int width) {
    std::vector<std::string> out;
    std::vector<std::string> src;
    {
        std::string cur;
        for (char c : text) {
            if (c == '\r') continue;
            if (c == '\n') {
                src.push_back(cur);
                cur.clear();
            } else {
                cur += c;
            }
        }
        src.push_back(cur);
    }
    bool fence = false;
    bool diff_fence = false;
    for (std::size_t si = 0; si < src.size(); ++si) {
        const std::string& ln = src[si];
        if (ln.rfind("```", 0) == 0) {
            if (fence) {
                fence = false;
                diff_fence = false;
            } else {
                fence = true;
                std::string lang = ln.substr(3);
                std::size_t b = 0, e = lang.size();
                while (b < e && lang[b] == ' ') ++b;
                while (e > b && lang[e - 1] == ' ') --e;
                diff_fence = (lang.substr(b, e - b) == "diff");
            }
            continue;
        }
        if (fence) {
            if (diff_fence) {
                std::string colored;
                if (!ln.empty() && ln[0] == '+') colored = md_diff_add(ln);
                else if (!ln.empty() && ln[0] == '-') colored = md_diff_del(ln);
                else colored = ln;
                for (const auto& w : wrap_ansi(colored, width)) out.push_back(w);
            } else {
                for (const auto& w : wrap_ansi(md_dim(ln), width)) out.push_back(w);
            }
            continue;
        }
        if (ln.empty()) {
            out.push_back("");
            continue;
        }
        if (is_hrule(ln)) {
            out.push_back(md_dim(hline(width)));
            continue;
        }
        // table: a header line followed by a | --- | delimiter line
        if (si + 1 < src.size() && ln.find('|') != std::string::npos && is_table_sep(src[si + 1])) {
            std::vector<std::vector<std::string>> rows;
            rows.push_back(split_row(ln));
            std::size_t j = si + 2;
            while (j < src.size() && !src[j].empty()) {
                rows.push_back(split_row(src[j]));
                ++j;
            }
            render_table(rows, width, out);
            si = j - 1;
            continue;
        }
        if (ln[0] == '#') {
            std::size_t h = 0;
            while (h < ln.size() && ln[h] == '#' && h < 6) ++h;
            std::size_t p = h;
            while (p < ln.size() && ln[p] == ' ') ++p;
            for (const auto& w : wrap_ansi(md_heading(ln.substr(p)), width)) out.push_back(w);
            continue;
        }
        if (ln.rfind("> ", 0) == 0) {
            for (const auto& w : wrap_ansi(md_yellow(ln.substr(2)), width)) out.push_back(w);
            continue;
        }
        // list item: optional indent + "- "/"* "/"+ " or "N. "
        std::size_t p = 0;
        while (p < ln.size() && ln[p] == ' ') ++p;
        std::string indent(p, ' ');
        std::string rest = ln.substr(p);
        bool is_list = false, ordered = false;
        std::string bullet, content;
        if (rest.size() >= 2 && (rest[0] == '-' || rest[0] == '*' || rest[0] == '+') && rest[1] == ' ') {
            is_list = true;
            bullet = "•";
            content = rest.substr(2);
        } else {
            std::size_t d = 0;
            while (d < rest.size() && rest[d] >= '0' && d <= '9') ++d;
            if (d > 0 && d + 1 < rest.size() && rest[d] == '.' && rest[d + 1] == ' ') {
                is_list = true;
                ordered = true;
                bullet = rest.substr(0, d + 1);
                content = rest.substr(d + 2);
            }
        }
        if (is_list) {
            const std::string cb = ordered ? md_enum(bullet) : md_bullet(bullet);
            for (const auto& w : wrap_ansi(indent + cb + " " + md_inline(content), width))
                out.push_back(w);
            continue;
        }
        for (const auto& w : wrap_ansi(md_inline(ln), width)) out.push_back(w);
    }
    if (out.empty()) out.push_back("");
    return out;
}

std::vector<std::string> wrap(const std::string& s, int width) {
    std::vector<std::string> lines;
    std::istringstream is(s);
    std::string word;
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) lines.push_back(cur);
        cur.clear();
    };
    while (is >> word) {
        if ((int)(cur.size() + (cur.empty() ? 0 : 1) + word.size()) > width && !cur.empty()) flush();
        if (!cur.empty()) cur += " ";
        cur += word;
        while ((int)cur.size() > width) {
            lines.push_back(cur.substr(0, width));
            cur = cur.substr(width);
        }
    }
    flush();
    if (lines.empty()) lines.push_back("");
    return lines;
}

struct Key {
    enum Code { None, Up, Down, Left, Right, Home, End, PageUp, PageDown, ShiftTab,
                Enter, NewLine, Backspace, Delete, Esc, Char, WheelUp, WheelDown, MouseDown,
                MouseRightDown, Paste } code = None;
    char ch = 0;
    int mx = 0;
    int my = 0;
    std::string paste;  // bracketed-paste payload; empty for keyboard-initiated paste
};

bool read_key(Key& k) {
    unsigned char c = 0;
    const ssize_t r = read(STDIN_FILENO, &c, 1);
    if (r != 1) {
        if (r == 0 || (r < 0 && errno == EINTR)) { k.code = Key::None; return true; }  // tick/resize: repaint
        return false;  // EOF/error
    }
    if (c == 27) {
        unsigned char c2 = 0, c3 = 0;
        if (read(STDIN_FILENO, &c2, 1) != 1) { k.code = Key::None; return true; }
        if (c2 == '\r') { k.code = Key::NewLine; return true; }  // Alt+Enter
        if (c2 != '[' && c2 != 'O') { k.code = Key::Esc; return true; }
        if (read(STDIN_FILENO, &c3, 1) != 1) { k.code = Key::None; return true; }
        if (c2 == '[' && c3 == 'Z') { k.code = Key::ShiftTab; return true; }
        if (c2 == '[' && c3 == 'M') {  // X10 mouse (legacy): ESC [ M <btn> <col> <row>
            unsigned char mb[3] = {0, 0, 0};
            if (read(STDIN_FILENO, mb, 3) != 3) { k.code = Key::None; return true; }
            const int btn = mb[0] - 32;
            k.mx = mb[1] - 32;
            k.my = mb[2] - 32;
            if (btn == 0) k.code = Key::MouseDown;
            else if (btn == 64) k.code = Key::WheelUp;
            else if (btn == 65) k.code = Key::WheelDown;
            else k.code = Key::None;
            return true;
        }
        if (c2 == '[' && c3 == '<') {  // SGR mouse report: ESC[<btn;col;row M|m
            unsigned char seq[32];
            int n = 1;
            seq[0] = '<';
            unsigned char b = 0;
            while (n < 31 && read(STDIN_FILENO, &b, 1) == 1) {
                seq[n] = b;
                ++n;
                if (b == 'M' || b == 'm') break;
            }
            int nums[3] = {0, 0, 0};
            int ni = 0;
            for (int i = 1; i < n && ni < 3; ++i) {
                if (seq[i] >= '0' && seq[i] <= '9') nums[ni] = nums[ni] * 10 + (seq[i] - '0');
                else if (seq[i] == ';' && ni < 2) ++ni;
            }
            k.mx = nums[1];
            k.my = nums[2];
            const bool pressed = (n >= 2 && seq[n - 1] == 'M');  // 'M' = press, 'm' = release
            if (nums[0] == 64) k.code = Key::WheelUp;
            else if (nums[0] == 65) k.code = Key::WheelDown;
            else if (nums[0] == 0 && pressed) k.code = Key::MouseDown;
            else if (nums[0] == 2 && pressed) k.code = Key::MouseRightDown;
            else k.code = Key::None;  // release / other buttons: consume, ignore
            return true;
        }
        if (c2 == '[' && c3 >= '0' && c3 <= '9') {
            // Parameterized CSI: consume params until the final byte (0x40-0x7E).
            unsigned char params[32];
            int pn = 0;
            params[pn++] = c3;
            unsigned char b = 0, fin = 0;
            while (pn < 30 && read(STDIN_FILENO, &b, 1) == 1) {
                if (b >= 0x40 && b <= 0x7E) { fin = b; break; }
                params[pn++] = b;
            }
            params[pn] = 0;
            if (fin == 'u') {
                // kitty keyboard protocol: CSI <code>;<mods> u
                int field[2] = {0, 0};
                int nfields = 0, cur = -1;
                for (int i = 0; i < pn; ++i) {
                    const unsigned char ch = params[i];
                    if (ch >= '0' && ch <= '9') {
                        if (cur < 0) cur = 0;
                        cur = cur * 10 + (ch - '0');
                    } else if (ch == ';') {
                        if (cur >= 0 && nfields < 2) field[nfields++] = cur;
                        cur = -1;
                    }
                }
                if (cur >= 0 && nfields < 2) field[nfields++] = cur;
                const int code = nfields > 0 ? field[0] : 0;
                const int mods = nfields > 1 ? field[1] : 1;
                const int mb = mods - 1;
                const bool shift = (mb & 1) != 0, alt = (mb & 2) != 0, ctrl = (mb & 4) != 0;
                if (code == 13) { k.code = (shift || alt) ? Key::NewLine : Key::Enter; return true; }
                if (code == 127) { k.code = Key::Backspace; return true; }
                if (code == 27) { k.code = Key::Esc; return true; }
                if (code == 9) { k.code = Key::None; return true; }  // Tab: unused
                if (ctrl && code >= 'a' && code <= 'z') {
                    const int ctl = code - 96;
                    if (ctl == 10) k.code = Key::NewLine;  // Ctrl+J
                    else if (ctl == 22) k.code = Key::Paste;  // Ctrl+V
                    else { k.code = Key::Char; k.ch = (char)ctl; }
                    return true;
                }
                // Shift+V pastes (kitty-protocol terminals report CSI 118;2u / 86;2u)
                if (shift && !ctrl && !alt && (code == 'v' || code == 'V')) {
                    k.code = Key::Paste;
                    return true;
                }
                if (!ctrl && !alt) {
                    int ch = code;
                    if (shift && ch >= 'a' && ch <= 'z') ch -= 32;
                    if ((ch >= 32 && ch < 127) || ch >= 160) {
                        k.code = Key::Char;
                        k.ch = (char)ch;
                        return true;
                    }
                }
                k.code = Key::None;
                return true;
            }
            if (fin == '~') {
                int code = 0;
                for (int i = 0; i < pn && params[i] != ';'; ++i)
                    if (params[i] >= '0' && params[i] <= '9') code = code * 10 + (params[i] - '0');
                if (code == 200) {  // bracketed paste: consume until ESC [ 201 ~
                    static const char k_term[] = "\033[201~";
                    constexpr std::size_t k_term_len = sizeof(k_term) - 1;
                    std::string payload;
                    std::size_t matched = 0;
                    unsigned char b = 0;
                    while (read(STDIN_FILENO, &b, 1) == 1) {
                        if (b == (unsigned char)k_term[matched]) {
                            // full match: terminator consumed, nothing to append
                            if (++matched == k_term_len) { matched = 0; break; }
                        } else {
                            if (matched) { payload.append(k_term, matched); matched = 0; }
                            if (b == (unsigned char)k_term[0]) matched = 1;  // restart match
                            else payload.push_back((char)b);
                        }
                    }
                    if (matched) payload.append(k_term, matched);  // partial match at EOF only
                    k.code = Key::Paste;
                    k.paste = std::move(payload);
                    return true;
                }
                switch (code) {
                    case 1: case 7: k.code = Key::Home; break;
                    case 3: k.code = Key::Delete; break;
                    case 4: case 8: k.code = Key::End; break;
                    case 5: k.code = Key::PageUp; break;
                    case 6: k.code = Key::PageDown; break;
                    default: k.code = Key::None; break;
                }
                return true;
            }
            switch (fin) {  // letter final byte, e.g. 1;2A = Shift+Up
                case 'A': k.code = Key::Up; break;
                case 'B': k.code = Key::Down; break;
                case 'C': k.code = Key::Right; break;
                case 'D': k.code = Key::Left; break;
                case 'H': k.code = Key::Home; break;
                case 'F': k.code = Key::End; break;
                default: k.code = Key::None; break;
            }
            return true;
        }
        switch (c3) {
            case 'A': k.code = Key::Up; return true;
            case 'B': k.code = Key::Down; return true;
            case 'C': k.code = Key::Right; return true;
            case 'D': k.code = Key::Left; return true;
            case 'H': case '1': k.code = Key::Home; return true;
            case 'F': case '4': k.code = Key::End; return true;
            case '5': k.code = Key::PageUp; return true;
            case '6': k.code = Key::PageDown; return true;
            case '3': k.code = Key::Delete; return true;
            default: k.code = Key::None; return true;
        }
    }
    if (c == '\r') { k.code = Key::Enter; return true; }
    if (c == '\n') { k.code = Key::NewLine; return true; }  // Ctrl+J
    if (c == 127 || c == 8) { k.code = Key::Backspace; return true; }
    if (c == 22) { k.code = Key::Paste; return true; }  // Ctrl+V (legacy byte form)
    k.code = Key::Char;
    k.ch = (char)c;
    return true;
}

std::atomic<bool> g_winch{false};
void on_winch(int) { g_winch.store(true); }

// ─── opencode-style wordmark ───────────────────────────────────────────────
// Left word "sophia" (muted) + right word "code" (opencode's glyphs, bold).
// Row 0 = ascender row (the 'h' in "sophia" and the 'd' in "code" rise into
// it); rows 1-3 = bodies. Words are joined by a single 1-column gap.
// Shadow markers: '_' = shadowed space, '^' = block-over-shadow (recessed).
static const char* k_logo_left[4] = {
    "               █    ▀",
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█ █  ▀▀█",
    "▀▀▀▄ █__█ █__█ █  █ █ █^^█",
    "▀▀▀▀ ▀▀▀▀ █▀▀▀ ▀  ▀ ▀ ▀▀▀▀",
};
static const char* k_logo_right[4] = {
    "             █     ",
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█",
    "█___ █__█ █__█ █^^^",
    "▀▀▀▀ ▀▀▀▀ ▀▀▀▀ ▀▀▀▀",
};

static void emit_logo_row(std::string& out, const std::string& row,
                           const std::string& fg) {
    std::size_t i = 0;
    while (i < row.size()) {
        const unsigned char b = static_cast<unsigned char>(row[i]);
        if (b == '_') {                       // shadowed space
            out += C::shadow; out += ' '; out += C::reset; ++i;
        } else if (b == '^') {                // block over shadow
            out += fg; out += C::shadow; out += "▀"; out += C::reset; ++i;
        } else if (b == '~') {                // shadow-fg block
            out += C::shadow_fg; out += "▀"; out += C::reset; ++i;
        } else if (b == ',') {                // shadow-fg lower block
            out += C::shadow_fg; out += "▄"; out += C::reset; ++i;
        } else {
            const int len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
            out += fg; out.append(row, i, len); out += C::reset; i += len;
        }
    }
}
static std::string seppia_repeat(const std::string& unit, int n) {
    std::string r; r.reserve((size_t)(n > 0 ? n : 0) * unit.size());
    for (int k = 0; k < n; ++k) r += unit; return r;
}

int run(const Config& cfg, const std::string& resume_path) {
    struct sigaction sa_winch;
    sigemptyset(&sa_winch.sa_mask);
    sa_winch.sa_handler = on_winch;
    sa_winch.sa_flags = 0;  // no SA_RESTART: a resize must interrupt read() so the loop repaints
    sigaction(SIGWINCH, &sa_winch, nullptr);
    g_color = true;
    Tty tty;
    if (!tty.ok) return repl(cfg, resume_path);  // fall back if raw mode fails
    State st;
    st.cfg = cfg;
    std::error_code ec;
    st.cwd = std::filesystem::current_path(ec).string();
    const std::string home = home_dir();
    if (st.cwd.rfind(home, 0) == 0) st.cwd = "~" + st.cwd.substr(home.size());
    {
        FILE* p = popen("git rev-parse --abbrev-ref HEAD 2>/dev/null", "r");
        if (p) {
            char b[128];
            if (fgets(b, sizeof(b), p)) {
                st.branch = trim(b);
            }
            pclose(p);
        }
    }
    // --- sessions (tabs): load tabs.json, or a single --resume FILE, or start fresh ---
    std::vector<Tab> tabs;
    if (!resume_path.empty()) {
        Tab t;  // legacy: one session file becomes one tab
        std::ifstream f(resume_path);
        json j;
        if (f && (f >> j) && j.is_object() && j.contains("messages") && j["messages"].is_array()) {
            t.history = j["messages"].get<std::vector<json>>();
            for (const json& m : t.history) {
                const std::string role = m.value("role", "?");
                t.log.push_back(Msg{role == "user" ? "user" : "assistant",
                                     m.value("content", std::string()), ""});
            }
            if (!t.log.empty()) t.title = t.log.front().text.substr(0, 40);
        }
        tabs.push_back(t);
    } else {
        tabs = load_tabs_json();
    }
    if (tabs.empty()) tabs.push_back(Tab{});
    // Session numbering: a persisted monotonic counter drives the "Sophia Agent-<dir>-s<N>"
    // identity. Backfill any tab lacking a number/tag (older tabs.json files).
    int session_seq = load_tabs_seq();
    if (session_seq <= 0) {
        session_seq = 1;
        for (const auto& t : tabs) session_seq = std::max(session_seq, t.session_num + 1);
    }
    for (auto& t : tabs) {
        if (t.session_num <= 0) t.session_num = session_seq++;
        if (t.session_tag.empty()) t.session_tag = rand_tag();
    }
    int active_tab = load_tabs_active();  // restore the previously-active tab
    if (active_tab < 0 || active_tab >= (int)tabs.size()) active_tab = (int)tabs.size() - 1;
    std::string title;
    int scroll = 0;
    {
        const Tab& t = tabs[active_tab];
        title = t.title;
        st.history = t.history;
        st.log = t.log;
        st.contexts = t.contexts;
        st.input = t.input;
        st.caret = t.caret;
        st.pastes = t.pastes;
        scroll = t.scroll;
        st.plan_mode = t.plan_mode;
        st.ctx_tokens = t.ctx_tokens;
    }
    auto stash_current = [&]() {
        Tab& t = tabs[active_tab];
        t.title = title;
        t.history = st.history;
        t.log = st.log;
        t.contexts = st.contexts;
        t.input = st.input;
        t.caret = st.caret;
        t.pastes = st.pastes;
        t.scroll = scroll;
        t.plan_mode = st.plan_mode;
        t.ctx_tokens = st.ctx_tokens;
    };
    auto load_active = [&]() {
        const Tab& t = tabs[active_tab];
        title = t.title;
        st.history = t.history;
        st.log = t.log;
        st.contexts = t.contexts;
        st.input = t.input;
        st.caret = t.caret;
        st.pastes = t.pastes;
        scroll = t.scroll;
        st.plan_mode = t.plan_mode;
        st.ctx_tokens = t.ctx_tokens;
    };
    auto switch_tab = [&](int i) {
        if (i == active_tab || i < 0 || i >= (int)tabs.size()) return;
        stash_current();
        active_tab = i;
        load_active();
    };
    auto new_tab = [&]() {
        stash_current();
        Tab t;
        t.session_num = session_seq++;
        t.session_tag = rand_tag();
        tabs.push_back(t);
        active_tab = (int)tabs.size() - 1;
        load_active();
        g_session_epoch.fetch_add(1);
    };
    auto close_tab = [&](int i) {
        if (i < 0 || i >= (int)tabs.size()) return;
        tabs.erase(tabs.begin() + i);
        if (tabs.empty()) {
            Tab t;
            t.session_num = session_seq++;
            t.session_tag = rand_tag();
            tabs.push_back(t);
            active_tab = 0;
        } else if (i == active_tab) {
            if (active_tab >= (int)tabs.size()) active_tab = (int)tabs.size() - 1;
        } else if (i < active_tab) {
            --active_tab;
        }
        load_active();
        g_session_epoch.fetch_add(1);
    };
    std::vector<std::array<int, 3>> tab_hits;   // (start col, end col, tab idx) on the tab bar
    std::vector<std::array<int, 3>> close_hits; // (start col, end col, tab idx) for × close buttons
    int plus_col = 0;                           // visible column of the "+" new-tab button
    bool ctx_open = false;                    // tab context menu open
    int ctx_tab = -1;                         // tab the context menu targets
    int ctx_sel = 0;                          // selected context menu item
    bool renaming = false;                    // tab rename mode active
    std::string rename_buf;                   // in-progress rename text
    int rename_idx = -1;                      // tab being renamed
    int ctx_menu_x = 1;                       // left column of the context menu
    int ctx_menu_w = 17;                      // width of the context menu
    // Execute a context-menu item for ctx_tab.
    auto run_ctx_item = [&](int idx) {
        if (idx == 0) {
            new_tab();
        } else if (idx == 1) {
            if (ctx_tab >= 0 && ctx_tab < (int)tabs.size()) {
                renaming = true;
                rename_idx = ctx_tab;
                rename_buf = tabs[(size_t)ctx_tab].title;
            }
        } else if (idx == 2) {
            if (ctx_tab >= 0 && ctx_tab < (int)tabs.size())
                copy_to_clipboard(tabs[(size_t)ctx_tab].id);
        } else if (idx == 3) {
            if (ctx_tab >= 0) close_tab(ctx_tab);
        }
    };
    std::vector<std::pair<int, int>> thought_rows;  // (screen row, msg idx) of visible "Thought" headers
    std::vector<std::pair<int, int>> activity_rows; // (screen row, msg idx) of visible activity summaries
    // copy-button hit regions: {screen row, col start, col end, msg idx} of the "[ copy ]" pill
    std::vector<std::array<int, 4>> copy_rows;
    int jump_row = -1;                             // row of the "Jump to latest" button (-1 = hidden)
    bool palette = false;
    int pal_sel = 0;
    bool quit = false;
    std::string busy_status;  // live agent activity for the footer: "Thinking…", "Processing…", "Writing…"
    bool stream_agent = false;    // true while the in-flight stream is the /v1/agent loop
    std::string stream_expanded;  // submitted prompt (for ctx accounting on finalize)
    std::chrono::steady_clock::time_point stream_t0;
    std::thread stream_worker;    // blocking curl/SSE reader; joined on done / exit
    std::string stream_tab_id;    // id of the tab that owns the in-flight stream ("" = none)
    std::vector<std::string> prompt_hist;  // previously submitted prompts (up/down recall)
    int hist_idx = -1;                     // -1 = not navigating history
    std::string hist_draft;                // unsent draft saved while navigating
    auto last_draw = std::chrono::steady_clock::now();
    Size sz = term_size();

    const std::vector<std::pair<std::string, std::string>> pal_cmds = {
        {"new session", "new"},     {"/help", "help"},
        {"/clear", "clear"},        {"/compact", "compact"},
        {"/models", "models"},      {"/status", "status"},
        {"/skills", "skills"},      {"/save", "save"},
        {"/mode", "mode"},        {"/exit", "exit"},
    };

    auto draw = [&]() {
        const int W = sz.w, H = sz.h;
        const long now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
        // busy animation: red block comet sweeping left→right (opencode-style), tail fades behind
        static const char* k_busy[] = {"██····", "▒██···", "·▒██··", "··▒██·", "···▒██"};
        const int busy_i = (int)((now_ms / 150) % 5);
        const char* spin = k_busy[busy_i];
        std::string o;
        // tab bar (row 1): one segment per session; active tab uses the live title, "+" opens a
        // new tab. Shared by the welcome and chat views so the bar is always reachable.
        auto draw_tabs = [&]() {
            tab_hits.clear();
            close_hits.clear();
            const int n = (int)tabs.size();
            std::vector<int> lw(n);
            long sum = 0;
            for (int i = 0; i < n; ++i) {
                lw[i] = (int)disp_width(i == active_tab ? title : tabs[i].title);
                sum += lw[i];
            }
            std::vector<int> aw = lw;  // allocated widths (shrunk when tight)
            // fixed chrome: 3 cols/tab (" x "), 3/separator, 3 for the trailing "  +"
            const long overhead = 3LL * n + 3 * (n > 0 ? n - 1 : 0) + 3;
            // if everything fits render full labels; otherwise shrink labels
            // (distributed) so no tab is silently dropped
            bool shrink = false;
            if (sum + overhead > W && n > 0) {
                const long avail = (long)W - overhead;
                if (avail >= n) {  // each tab can get ~1 col; else fall back to dropping
                    shrink = true;
                    // The active tab gets ~2x the width of an inactive one so its title
                    // stays the most legible; each is capped by its real width, and
                    // unit*(n+1) <= avail keeps the bar from overflowing.
                    const long unit = std::max<long>(1, avail / (n + 1));
                    for (int i = 0; i < n; ++i) {
                        const long cap = (i == active_tab) ? 2 * unit : unit;
                        aw[i] = (int)std::min<long>((long)lw[i], cap);
                    }
                }
            }
            int col = 1;  // next visible column (1-based)
            for (int i = 0; i < n; ++i) {
                const bool active = (i == active_tab);
                const std::string full = (i == active_tab) ? title : tabs[i].title;
                std::string label;
                if (!shrink) {
                    if (col + (int)disp_width(full) + 8 > W) break;  // extreme: drop
                    label = full;
                } else if ((int)disp_width(full) <= aw[i]) {
                    label = full;
                } else if (aw[i] <= 0) {
                    label = "";
                } else if (aw[i] == 1) {
                    label = "…";
                } else {
                    label = clip_cols(full, (std::size_t)(aw[i] - 1)) + "…";
                }
                const int seg_start = col;
                o += (active ? std::string("\033[1m") + std::string(C::text) : std::string(C::dim)) +
                     " " + label + " " + (active ? std::string(C::reset) : std::string());
                col += 2 + (int)disp_width(label);
                tab_hits.push_back({seg_start, col, i});  // label click → switch
                const int x0 = col;
                o += std::string(C::dim) + "×";
                col += 1;
                close_hits.push_back({x0, col, i});  // × click → close tab
                if (i + 1 < n) {
                    o += std::string(C::dim) + " │ ";
                    col += 3;
                }
            }
            o += std::string(C::reset) + "  ";
            col += 2;
            plus_col = col;
            o += std::string(C::secondary) + "+" + std::string(C::reset);
        };
        o += "\033[2J\033[H";
        auto draw_ctx_menu = [&]() {
            if (!ctx_open || ctx_tab < 0 || ctx_tab >= (int)tabs.size()) return;
            const char* k_ctx_items[] = {"New Session", "Rename", "Copy session ID", "Close"};
            for (int j = 0; j < 4; ++j) {
                const bool sel = (j == ctx_sel);
                const std::string item = k_ctx_items[j];
                const int pad = ctx_menu_w - 2 - (int)disp_width(item);
                o += "\033[" + std::to_string(2 + j) + ";" + std::to_string(ctx_menu_x) + "H";
                o += std::string(C::panel) + (sel ? std::string(C::text) : std::string(C::muted));
                o += (sel ? std::string("▸ ") : std::string("  ")) + item;
                if (pad > 0) o += std::string((size_t)pad, ' ');
                o += C::reset;
            }
        };
        if (st.log.empty()) {
            // opencode-style welcome: centered wordmark, composer box, footer
            draw_tabs();
            const bool full_logo = W >= 48;
            const int logo_w = full_logo ? 46 : 26;
            const int lpad = (W - logo_w) / 2;
            const int ltop = (H - 8) / 3;
            const std::string fg_l = C::dim;
            const std::string fg_r = std::string("\033[1m") + C::text;
            for (int r = 0; r < 4; ++r) {
                if (!full_logo && r == 0) continue;
                std::string line;
                const std::string lrow = k_logo_left[r];
                emit_logo_row(line, lrow, fg_l);
                if (full_logo) {
                    int lc = cells(lrow, lrow.size());
                    for (; lc < 26; ++lc) line += " ";
                    line += " ";
                    emit_logo_row(line, k_logo_right[r], fg_r);
                }
                o += "\033[" + std::to_string(ltop + r) + ";1H" +
                     std::string(lpad > 0 ? (size_t)lpad : 0, ' ') + line;
            }            const int cw = std::min(W - 8, 72);
            const int cl = (W - cw) / 2;
            const int ctop = (H - 8) / 3 + 7;
            const std::string ph = "Ask anything…  \"What is the tech stack of this project?\"";
            // composer box grows with the input's line count (opencode-style)
            const std::string model =
                st.cfg.model.empty() ? "qwen4-dflash (seppia)" : st.cfg.model + " (seppia)";
            const std::string mode = st.plan_mode ? "Plan" : "Build";
            const int meta_vis = 2 + (int)mode.size() + 3 + (int)model.size();
            std::vector<std::string> ilines;
            {
                std::string cur;
                for (char ch : st.input) {
                    if (ch == '\n') { ilines.push_back(chips_display(cur, st.pastes)); cur.clear(); }
                    else cur += ch;
                }
                ilines.push_back(chips_display(cur, st.pastes));
            }
            const int nl = (int)ilines.size();
            // opencode caps the composer at max(6, height/3) rows; scroll past that
            int w_caret_line = 0, w_caret_col = 0;  // display col within the caret's line
            {
                for (std::size_t i = 0; i < st.caret && i < st.input.size(); ++i) {
                    if (st.input[i] == '\n') { ++w_caret_line; w_caret_col = 0; continue; }
                    const unsigned char u = (unsigned char)st.input[i];
                    if (is_paste_marker(u)) w_caret_col += (int)disp_width(paste_chip(paste_slot(u), st.pastes));
                    else if ((u & 0xC0) != 0x80) ++w_caret_col;
                }
            }
            const int w_max = std::max(6, H / 3);
            const int w_vis = nl < w_max ? nl : w_max;
            int w_first = 0;
            if (nl > w_max) {
                w_first = w_caret_line - (w_max - 1);
                if (w_first < 0) w_first = 0;
                if (w_first > nl - w_max) w_first = nl - w_max;
            }
            o += "\033[" + std::to_string(ctop) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + std::string((size_t)(cw - 1 > 0 ? cw - 1 : 0), ' ') + C::reset;
            for (int li = 0; li < w_vis; ++li) {
                const bool phl = (li == 0 && st.input.empty());
                const std::string& raw = phl ? ph : ilines[w_first + li];
                const int avail = cw - 3 > 0 ? cw - 3 : 0;
                std::string content;
                const int raw_w = (int)disp_width(raw);
                if (raw_w <= avail) {
                    content = raw;
                } else if (avail >= 1) {
                    content = clip_cols(raw, (std::size_t)(avail - 1)) + "…";
                }
                const int lw = (int)disp_width(content);
                const int pad = avail - lw > 0 ? avail - lw : 0;
                o += "\033[" + std::to_string(ctop + 1 + li) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                     C::reset + C::panel + "  " +
                     (phl ? (std::string(C::dim) + content) : (std::string(C::text) + content)) +
                     std::string((size_t)pad, ' ') + C::reset;
            }
            o += "\033[" + std::to_string(ctop + w_vis +1) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + std::string((size_t)(cw - 1 > 0 ? cw - 1 : 0), ' ') + C::reset;
            o += "\033[" + std::to_string(ctop + w_vis +2) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + "  " + std::string(C::red) + mode +
                 std::string(C::dim) + " · " + std::string(C::text) + model +
                 std::string((size_t)(cw - 1 - meta_vis > 0 ? cw - 1 - meta_vis : 0), ' ') +
                 C::reset;
            o += "\033[" + std::to_string(ctop + w_vis +3) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + std::string((size_t)(cw - 1 > 0 ? cw - 1 : 0), ' ') + C::reset;
            // prompt footer under the box
            const std::string loc = st.cwd + (st.branch.empty() ? "" : ":" + st.branch);
            const std::string hints = "shift+tab agents   ctrl+p commands";
            o += "\033[" + std::to_string(ctop + w_vis +4) + ";1H" + std::string(cl, ' ') + C::dim + loc;
            if (cw >= (int)loc.size() + (int)hints.size() + 2)
                o += std::string((size_t)(cw - loc.size() - hints.size()), ' ') + hints;
            o += C::reset;
            // version badge, bottom-right (opencode-style), muted
            if (W >= 64) {
                const std::string ver = k_sophia_version;
                o += "\033[" + std::to_string(H) + ";1H" +
                     std::string((size_t)(W - 2 - (int)ver.size()), ' ') + std::string(C::dim) + ver +
                     C::reset;
            }
            draw_ctx_menu();
            // place the cursor at the caret's line/column inside the (scrolled) composer
            int wcl = w_caret_line - w_first;
            if (wcl < 0) wcl = 0;
            if (wcl >= w_vis) wcl = w_vis - 1;
            o += "\033[" + std::to_string(ctop + 1 + wcl) + ";" +
                 std::to_string(cl + 4 + w_caret_col) + "H";
            write(STDOUT_FILENO, o.data(), o.size());
            return;
        }
        std::vector<std::string> ilines;
        {
            std::string cur;
            for (char ch : st.input) {
                if (ch == '\n') { ilines.push_back(chips_display(cur, st.pastes)); cur.clear(); }
                else cur += ch;
            }
            ilines.push_back(chips_display(cur, st.pastes));
        }
        const int nl = (int)ilines.size();
        // caret line/col within the input (computed once; reused for scroll window + cursor)
        int caret_line = 0, caret_col = 0;  // caret_col = display col within the caret's line
        {
            for (std::size_t i = 0; i < st.caret && i < st.input.size(); ++i) {
                if (st.input[i] == '\n') { ++caret_line; caret_col = 0; continue; }
                const unsigned char u = (unsigned char)st.input[i];
                if (is_paste_marker(u)) caret_col += (int)disp_width(paste_chip(paste_slot(u), st.pastes));
                else if ((u & 0xC0) != 0x80) ++caret_col;
            }
        }
        // opencode caps the composer at max(6, height/3) rows; scroll past that, caret stays visible
        const int max_lines = std::max(6, H / 3);
        const int vis = nl < max_lines ? nl : max_lines;
        int first_line = 0;
        if (nl > max_lines) {
            first_line = caret_line - (max_lines - 1);
            if (first_line < 0) first_line = 0;
            if (first_line > nl - max_lines) first_line = nl - max_lines;
        }
        const int composer_top = H - vis - 5;   // composer panel: top pad + input + gap + meta + bottom pad
        const int body_h = composer_top - 4;    // row 2 is a margin below the tab bar; message rows shrink to fit, plus a gap row for "Jump to latest"
        // hide the sidebar on narrow/tight terminals so the main pane stays readable
        const int side_w = (st.log.empty() || W < 100) ? 0 : 30;
        const int main_w = W - side_w - 1;
        // true when a stream is running AND the user is viewing the tab that owns it
        const auto stream_busy_here = [&]() {
            return !stream_tab_id.empty() && g_stream_running.load() && active_tab >= 0 &&
                   active_tab < (int)tabs.size() && tabs[(size_t)active_tab].id == stream_tab_id;
        };
        std::vector<std::string> lines;
        std::vector<std::pair<int, int>> thought_hdrs;   // (line index, msg index) of "Thought" headers
        std::vector<std::pair<int, int>> activity_hdrs;  // (line index, msg idx) of activity summaries
        std::vector<std::pair<int, int>> copy_hdrs;     // (line index, msg idx) of "[ copy ]" pills
        for (size_t mi = 0; mi < st.log.size(); ++mi) {
            const Msg& m = st.log[mi];
            if (m.role == "user") {
                // sent message rendered as a full-width composer-style box: blue ┃ bar +
                // panel background stretching to the pane edge, with top/bottom padding
                // rows so it reads as a distinct block (matches the input composer)
                std::vector<std::string> wl = wrap(strip_md(m.text), std::max(8, main_w - 4));
                if (wl.empty()) wl.push_back("");
                const std::string padrow = std::string(C::blue) + "┃" + C::reset + C::panel +
                                           std::string((size_t)std::max(0, main_w - 1), ' ') +
                                           C::reset;
                lines.push_back(padrow);  // top padding
                for (const auto& l : wl) {
                    const int used = (int)disp_width(l);
                    const int pad = (main_w - 3) - used;
                    lines.push_back(std::string(C::blue) + "┃" + C::reset + C::panel + "  " +
                                    std::string(C::text) + l + C::panel +
                                    (pad > 0 ? std::string((size_t)pad, ' ') : std::string()) +
                                    C::reset);
                }
                lines.push_back(padrow);  // bottom padding
                lines.push_back("");      // gap to the next message
            } else {
                if (!m.reasoning.empty()) {
                    thought_hdrs.push_back({(int)lines.size(), (int)mi});
                    lines.push_back(std::string(C::dim) + (m.think_open ? "▾" : "▸") +
                                    " Thought" + C::reset);
                    if (m.think_open) {
                        for (auto& l : wrap(strip_md(m.reasoning), main_w - 3))
                            lines.push_back(std::string(C::dim) + "▎ " + C::reset +
                                            std::string(C::muted) + l + C::reset);
                    }
                }
                if (!m.tools.empty()) {
                    activity_hdrs.push_back({(int)lines.size(), (int)mi});
                    int n_read = 0, n_cmd = 0, n_edit = 0, n_tool = 0;
                    for (const auto& t : m.tools) {
                        if (t.name == "read") ++n_read;
                        else if (t.name == "bash" || t.name == "shell" || t.name == "command") ++n_cmd;
                        else if (t.name == "edit" || t.name == "write" || t.name == "patch") ++n_edit;
                        else ++n_tool;
                    }
                    auto plural = [](int n, const char* s) {
                        return std::to_string(n) + " " + s + (n == 1 ? "" : "s");
                    };
                    std::vector<std::string> parts;
                    if (n_read) parts.push_back(plural(n_read, "read"));
                    if (n_cmd) parts.push_back(plural(n_cmd, "command"));
                    if (n_edit) parts.push_back(plural(n_edit, "edit"));
                    if (n_tool) parts.push_back(plural(n_tool, "tool"));
                    std::string label;
                    for (size_t i = 0; i < parts.size(); ++i) {
                        if (i) label += ", ";
                        label += parts[i];
                    }
                    lines.push_back(std::string(C::dim) + (m.tools_open ? "−" : "+") + " " +
                                    label + C::reset);
                    if (m.tools_open) {
                        for (const auto& t : m.tools) {
                            const char* mark = t.done ? (t.ok ? "✓" : "✗") : "…";
                            lines.push_back(std::string(C::dim) + "    " + mark + " " + t.name +
                                            (t.note.empty() ? std::string() : "  " + t.note) + C::reset);
                        }
                    }
                }
                if (!m.reasoning.empty() || !m.tools.empty())
                    lines.push_back("");  // keep the meta block clear of the response
                for (auto& l : render_md(m.text, main_w - 2))
                    lines.push_back(l);
                if (!m.text.empty()) {
                    lines.push_back("");  // breathe between the response and its actions
                    // per-response action row: "[ copy ]" pill; click to copy the response
                    copy_hdrs.push_back({(int)lines.size(), (int)mi});
                    lines.push_back(std::string(C::panel) + std::string(C::secondary) + " copy " +
                                    C::reset);
                }
                if (!m.meta.empty()) {
                    lines.push_back("");  // gap between the response and the inference details
                    lines.push_back(m.meta);
                }
                lines.push_back("");
            }
        }
        // clamp scroll to the actual scrollable range so "Jump to latest" never
        // appears when all content already fits (wheel/page keys can set scroll
        // past the content height)
        {
            const long hi = std::max(0L, (long)lines.size() - (long)body_h);
            scroll = (int)std::clamp((long)scroll, 0L, hi);
        }
        const size_t start = lines.size() > (size_t)body_h + (size_t)scroll
                                 ? lines.size() - (size_t)body_h - (size_t)scroll : 0;
        // map visible "Thought" headers to screen rows so a click can collapse/expand them
        thought_rows.clear();
        for (const auto& th : thought_hdrs) {
            const int sr = th.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) thought_rows.push_back({sr, th.second});
        }
        activity_rows.clear();
        for (const auto& ah : activity_hdrs) {
            const int sr = ah.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) activity_rows.push_back({sr, ah.second});
        }
        // map "[ copy ]" pills to screen rows + column span so a click copies that response
        copy_rows.clear();
        for (const auto& ch : copy_hdrs) {
            const int sr = ch.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) copy_rows.push_back({sr, 1, 7, ch.second});
        }
        std::vector<std::string> side;
        if (side_w > 0) {
            for (auto& l : wrap(title, side_w - 4))
                side.push_back(std::string("\033[1m") + C::text + l + C::reset);
            side.push_back("");
            side.push_back(std::string(C::dim) + "Context" + C::reset);
            side.push_back(fmt_commas(st.ctx_tokens) + " tokens");
            if (st.ctx_max > 0)
                side.push_back(std::to_string(st.ctx_tokens * 100 / st.ctx_max) + "% used");
        }
        jump_row = -1;
        for (int r = 1; r <= H; ++r) {
            o += "\033[" + std::to_string(r) + ";1H";
            if (r == 1) {
                draw_tabs();
                continue;
            }
            // main pane: confined to the left of the sidebar
            if (r >= 3 && r <= 2 + body_h) {
                const size_t li = start + (size_t)(r - 3);
                if (li < lines.size()) o += lines[li];
            } else if (r == composer_top - 1) {
                // gap row: "Jump to latest" button when scrolled up
                if (scroll > 0) {
                    const std::string btn = "Jump to latest ↓";
                    const int blen = (int)disp_width(btn);
                    const int lead = main_w - blen > 0 ? main_w - blen : 0;
                    jump_row = r;
                    o += std::string((size_t)lead, ' ') +
                         std::string(C::panel) + std::string(C::secondary) + btn + C::reset;
                }
            } else if (r == composer_top) {
                // composer panel: top padding row (welcome-screen composer style)
                o += std::string(C::blue) + "┃" + C::reset + C::panel +
                     std::string((size_t)(main_w - 1), ' ') + C::reset;
            } else if (r > composer_top && r <= composer_top + vis) {
                const int li = r - composer_top - 1;
                std::string content;
                if (st.input.empty() && li == 0) {  // placeholder guard (clipped to fit)
                    const std::string ph = "Ask anything…  \"Fix a TODO in the codebase\"";
                    const int avail = main_w - 3 > 0 ? main_w - 3 : 0;
                    std::string phc;
                    if ((int)disp_width(ph) <= avail) {
                        phc = ph;
                    } else if (avail >= 1) {
                        phc = clip_cols(ph, (std::size_t)(avail - 1)) + "…";
                    }
                    content = std::string(C::dim) + phc + C::reset;
                } else
                    content = clip_cols(ilines[first_line + li], (std::size_t)(main_w - 3));
                const int used = (int)disp_width(content);
                const int pad = main_w - 3 - used;
                o += std::string(C::blue) + "┃" + C::reset + C::panel + "  " +
                     std::string(C::text) + content + C::panel +
                     (pad > 0 ? std::string((size_t)pad, ' ') : std::string()) + C::reset;
            } else if (r == composer_top + vis + 1) {
                // gap row between input and meta (opencode-style spacing)
                o += std::string(C::blue) + "┃" + C::reset + C::panel +
                     std::string((size_t)(main_w - 1), ' ') + C::reset;
            } else if (r == composer_top + vis + 2) {
                // meta row inside the composer panel: mode · model
                const std::string model =
                    st.cfg.model.empty() ? "qwen4-dflash (seppia)" : st.cfg.model + " (seppia)";
                const std::string meta = std::string(C::primary) + (st.plan_mode ? "Plan" : "Build") +
                                         std::string(C::dim) + " · " + std::string(C::muted) + model;
                const int mpad = main_w - 3 - (int)disp_width(meta);
                o += std::string(C::blue) + "┃" + C::reset + C::panel + "  " + meta +
                     (mpad > 0 ? std::string((size_t)mpad, ' ') : std::string()) + C::reset;
            } else if (r == composer_top + vis + 3) {
                // composer panel: bottom padding row
                o += std::string(C::blue) + "┃" + C::reset + C::panel +
                     std::string((size_t)(main_w - 1), ' ') + C::reset;
            } else if (r == H - 1) {
                if (stream_busy_here()) {
                    // current task: what the agent is doing right now
                    o += std::string(C::muted) +
                         (busy_status.empty() ? std::string("Thinking…") : busy_status) + C::reset;
                }
            } else if (r == H) {
                // main-area footer: busy indicator (or usage) left, key hints right
                const std::string right = "shift+tab agents   ctrl+p commands";
                if (stream_busy_here()) {
                    o += std::string(C::red) + spin + C::reset + " " +
                         std::string(C::dim) + "esc interrupt" + C::reset;
                    const int left_w = (int)disp_width(spin) + 1 + (int)disp_width("esc interrupt");
                    const int gap = main_w - left_w - (int)right.size();
                    if (gap >= 2) o += std::string((size_t)gap, ' ') + right;
                } else {
                    const std::string usage = st.ctx_tokens > 0
                                                  ? fmt_short(st.ctx_tokens) + " (" +
                                                        std::to_string(st.ctx_tokens * 100 / st.ctx_max) + "%)"
                                              : "";
                    o += std::string(C::dim) + usage;
                    const int gap = main_w - (int)usage.size() - (int)right.size();
                    if (gap >= 2) o += std::string((size_t)gap, ' ') + right;
                }
                o += C::reset;
            }
            // sidebar: full-height right column, padded like opencode (1 top/bottom, 2 left/right)
            if (side_w > 0) {
                const int si = r - 2;
                std::string content;
                if (si >= 1 && si - 1 < (int)side.size())
                    content = side[si - 1];
                else if (r == H - 1)
                    content = st.cwd + (st.branch.empty() ? "" : ":" + st.branch);
                int pad = side_w - 2 - (int)disp_width(content);
                if (pad < 0) pad = 0;
                o += "\033[" + std::to_string(W - side_w + 1) + "G" + std::string(C::panel) + "  " +
                     content + std::string(C::panel) + std::string((size_t)pad, ' ') + C::reset;
            }
        }        if (palette) {
            const int bw = 34;
            const int bx = (W - bw) / 2;
            const int by = (H - (int)pal_cmds.size() - 2) / 2;
            for (int i = 0; i <= (int)pal_cmds.size() + 1; ++i) {
                o += "\033[" + std::to_string(by + i) + ";" + std::to_string(bx + 1) + "H";
                if (i == 0 || i == (int)pal_cmds.size() + 1)
                    o += std::string(C::panel) + std::string((size_t)bw, ' ') + C::reset;
                else {
                    const size_t ci = (size_t)(i - 1);
                    const bool sel = (int)(i - 1) == pal_sel;
                    o += std::string(C::panel) + (sel ? std::string(C::red) + "▸ " : "   ") +
                         (sel ? std::string(C::text) : std::string(C::dim)) + pal_cmds[ci].first +
                         C::reset + std::string((size_t)(bw - 4), ' ') + C::reset;
                }
            }
        }
        draw_ctx_menu();
        // cursor sits on the caret's line within the visible (scrolled) window
        int cl = caret_line - first_line;
        if (cl < 0) cl = 0;
        if (cl >= vis) cl = vis - 1;
        o += "\033[" + std::to_string(composer_top + 1 + cl) + ";" +
             std::to_string(4 + caret_col) + "H";
        write(STDOUT_FILENO, o.data(), o.size());
    };

    auto redraw = [&]() {
        last_draw = std::chrono::steady_clock::now();
        draw();
    };

    // write the current conversation to the sessions dir so it is not lost
    auto persist_session = [&]() {
        if (st.history.empty()) return;
        const std::string dir = sessions_dir();
        std::error_code pec;
        std::filesystem::create_directories(dir, pec);
        const std::string path =
            dir + "/" +
            std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json";
        std::ofstream f(path);
        if (f) f << json{{"url", st.cfg.url}, {"messages", st.history}}.dump(2);
    };

    // slash-command handling shared with palette
    auto run_command = [&](const std::string& name, const std::string& arg) -> bool {
        if (name == "exit" || name == "quit" || name == "q") { quit = true; return true; }
        std::string out;
        if (name == "help") out = "commands: /help /clear /model /models /status /mode /compact /skills /save /add /exit";
        else if (name == "clear") { st.history.clear(); st.log.clear(); st.contexts.clear(); out = "history cleared"; }
        else if (name == "model") { st.cfg.model = arg; save_config(st.cfg); out = "model: " + (arg.empty() ? "(server default)" : arg); }
        else if (name == "models") {
            const json j = json::parse(fetch_text(st.cfg.url + "/v1/models"), nullptr, false);
            if (j.is_discarded()) out = "could not reach server";
            else {
                for (const json& m : j.value("data", json::array())) out += "  " + m.value("id", "?") + "\n";
            }
        } else if (name == "status") {
            const json j = json::parse(fetch_text(st.cfg.url + "/v1/stats"), nullptr, false);
            if (j.is_discarded()) out = "could not reach server";
            else out = "  model: " + j.value("model", "?") + "\n  ctx: " +
                       std::to_string(j.value("kv", json::object()).value("used_tokens", 0)) + " / " +
                       std::to_string(j.value("kv", json::object()).value("max_tokens", 0));
        } else if (name == "mode") {
            st.plan_mode = (arg == "plan") ? true : (arg == "build" ? false : !st.plan_mode);
            out = std::string("mode: ") + (st.plan_mode ? "plan" : "build");
        } else if (name == "skills") {
            const auto found = seppia::skills::load_skills(
                seppia::skills::default_dirs(std::filesystem::current_path()));
            if (found.empty()) out = "no skills found";
            else for (const auto& s : found) out += "  " + s.name + "  " + s.description + "\n";
        } else if (name == "save") {
            const std::string dir = sessions_dir();
            std::filesystem::create_directories(dir, ec);
            const std::string path = arg.empty()
                ? dir + "/" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json"
                : arg;
            std::ofstream f(path);
            if (f) f << json{{"url", st.cfg.url}, {"messages", st.history}}.dump(2);
            out = f ? "saved " + path : "could not write " + path;
        } else if (name == "add") {
            std::string block;
            std::size_t total = 0;
            add_path(arg, block, total, 0);
            if (total > 0) { st.contexts.push_back(block); out = "added " + arg + " (" + std::to_string(total) + " bytes)"; }
            else out = "nothing added for " + arg;
        } else if (name == "compact") {
            if (st.history.empty()) out = "nothing to compact";
            else {
                std::string transcript;
                for (const json& m : st.history)
                    transcript += m.value("role", "?") + ": " + m.value("content", std::string()) + "\n";
                const json cbody = {{"messages", {json{{"role", "user"},
                                              {"content", "Summarize this conversation for continuation. "
                                              "Keep goals, decisions, file paths, and open questions.\n" + transcript}}}},
                                    {"stream", false}};
                std::string recap;
                const std::size_t before = st.history.size();
                if (chat_oneshot(st.cfg, cbody, recap) && !recap.empty()) {
                    st.history = {json{{"role", "system"}, {"content", "[compact recap]\n" + recap}}};
                    st.log.push_back(Msg{"system", "compacted " + std::to_string(before) + " messages into a recap", ""});
                    out = "compacted";
                } else out = "compaction failed";
            }
        } else out = "unknown command: /" + name;
        st.log.push_back(Msg{"system", out, ""});
        return false;
    };

    // Interrupt the in-flight stream: set the cancel flag AND kill curl so the
    // blocking fgets inside stream_sse unblocks (the flag alone cannot wake it).
    auto cancel_stream = [&]() {
        g_cancel.store(true);
        const long pid = g_strm_pid.load();
        if (pid > 0) kill(pid, SIGTERM);
    };

    // Apply one normalized stream event to the assistant message being streamed.
    // Runs only on the UI thread (drained from the worker's queue), so st.log is
    // never touched concurrently with draw().
    auto apply_stream_event = [&](const std::string& ev, const json& obj) {
        if (st.log.empty()) st.log.push_back(Msg{"assistant", "", ""});  // log cleared mid-stream
        if (ev == "delta") {
            const std::string rc = obj.value("reasoning", std::string());
            if (!rc.empty()) {
                st.log.back().reasoning += rc;
                busy_status = "Thinking…";
            }
            const std::string content = obj.value("content", std::string());
            if (!content.empty()) {
                busy_status = "Writing…";
                st.log.back().text += content;
            }
        } else if (ev == "tool_call") {
            busy_status = "Processing…";
            const std::string tname = obj.value("name", std::string("?"));
            const std::string targs = obj.value("arguments", std::string());
            const json parsed = json::parse(targs, nullptr, false);
            if (tname == "edit" && parsed.is_object() && parsed.contains("old_string") &&
                parsed.contains("new_string")) {
                st.log.back().text +=
                    "\n" + format_edit_diff(parsed.value("path", std::string("?")),
                                              parsed.value("old_string", std::string()),
                                              parsed.value("new_string", std::string()));
            }
            st.log.back().tools.push_back(ToolUse{tname, tool_note(parsed, targs), false, false});
        } else if (ev == "tool_result") {
            if (!st.log.back().tools.empty()) {
                st.log.back().tools.back().ok = obj.value("ok", false);
                st.log.back().tools.back().done = true;
            }
        } else if (ev == "error") {
            st.log.back().text += "\nerror: " + obj.value("message", std::string("?")) + "\n";
        } else if (ev == "usage") {
            st.ctx_tokens = obj.value("total_tokens", st.ctx_tokens);
        }
    };

    // Finalize the streamed message once the worker signals completion.
    auto finalize_stream = [&](bool ok) {
        if (st.log.empty()) { redraw(); return; }  // nothing to finalize (log cleared mid-stream)
        const std::chrono::duration<double> el = std::chrono::steady_clock::now() - stream_t0;
        const long gen = (long)st.log.back().text.size() / 4;
        const std::string model_disp =
            "Sophia " + (st.cfg.model.empty() ? "qwen4-dflash" : st.cfg.model);
        char tail[96];
        snprintf(tail, sizeof(tail), " · %s · %.0fs · %.1f tok/s",
                 model_disp.c_str(), el.count(),
                 el.count() > 0 ? (double)gen / el.count() : 0.0);
        if (stream_agent) {
            st.log.back().meta = std::string(C::orange) + "Build" + C::reset +
                                 std::string(C::muted) + tail + C::reset;
            if (!st.log.back().text.empty()) {
                st.ctx_tokens +=
                    (long)(stream_expanded.size() / 4) + (long)st.log.back().text.size() / 4;
                st.history.push_back({{"role", "assistant"}, {"content", st.log.back().text}});
            }
            if (st.log.back().text.empty())
                st.log.back().text =
                    ok ? "(no response - is the server running with --agent ?)" : "(interrupted)";
        } else {
            st.log.back().meta = std::string(C::orange) + (st.plan_mode ? "Plan" : "Build") +
                                 C::reset + std::string(C::muted) + tail + C::reset;
            if (gen > 0) {
                st.ctx_tokens += (long)(stream_expanded.size() / 4) + gen;
                st.history.push_back({{"role", "assistant"}, {"content", st.log.back().text}});
            }
            if (!ok) {
                if (st.log.back().text.empty())
                    st.log.back().text = "could not reach server (is the sophia server running?)";
                else
                    st.log.push_back(Msg{"error", "(interrupted)", ""});
            }
        }
        redraw();
    };

    // Drain events queued by the stream worker into the conversation. Called
    // every main-loop tick so the UI stays live while the agent is busy.
    auto drain_stream = [&]() {
        // if the tab that owns the stream was closed, stop the orphaned request
        if (!stream_tab_id.empty()) {
            bool owns = false;
            for (const auto& t : tabs)
                if (t.id == stream_tab_id) { owns = true; break; }
            if (!owns) {
                g_cancel.store(true);
                const long pid = g_strm_pid.load();
                if (pid > 0) kill(pid, SIGTERM);
                if (stream_worker.joinable()) stream_worker.join();
                g_stream_running.store(false);
                stream_tab_id.clear();
                busy_status.clear();
                return;
            }
        }
        // only apply events while the user is viewing the tab that owns the stream;
        // otherwise they queue up and apply on return, so switching tabs is safe
        if (stream_tab_id.empty() || active_tab < 0 || active_tab >= (int)tabs.size() ||
            tabs[(size_t)active_tab].id != stream_tab_id)
            return;
        std::deque<StreamEv> local;
        {
            std::lock_guard<std::mutex> lk(g_strm_mtx);
            local.swap(g_strm_q);
        }
        bool done = false;
        bool ok = false;
        for (const auto& e : local) {
            if (e.ev == "__done__") {
                done = true;
                ok = e.obj.value("ok", false);
                continue;
            }
            apply_stream_event(e.ev, e.obj);
        }
        if (done) {
            busy_status.clear();
            stream_tab_id.clear();
            finalize_stream(ok);
            if (stream_worker.joinable()) stream_worker.join();
        }
    };

    auto submit = [&]() {
        if (g_stream_running.load()) return;  // one stream at a time; Esc/Ctrl-C cancels it
        std::string raw = expand_pastes(st.input, st.pastes);  // chips → full payload
        st.input.clear();
        st.pastes.clear();
        st.caret = 0;
        scroll = 0;
        if (raw.empty()) return;
        prompt_hist.push_back(raw);
        hist_idx = -1;
        if (raw[0] == '/') {
            const std::string cmd = trim(raw.substr(1));
            const std::size_t sp = cmd.find(' ');
            const std::string name = sp == std::string::npos ? cmd : cmd.substr(0, sp);
            const std::string arg = sp == std::string::npos ? "" : trim(cmd.substr(sp + 1));
            if (name == "new") { new_tab(); }
            else run_command(name, arg);
            redraw();
            return;
        }
        if (title == "New session" && g_title_req_epoch.load() != g_session_epoch.load()) {
            g_title_req_epoch.store(g_session_epoch.load());
            request_ai_title(st.cfg, raw, g_session_epoch.load());
        }
        st.log.push_back(Msg{"user", raw, ""});
        const std::string expanded = expand_mentions(raw);
        st.history.push_back({{"role", "user"}, {"content", expanded}});
        stream_expanded = expanded;
        stream_t0 = std::chrono::steady_clock::now();
        stream_agent = !st.plan_mode;
        st.log.push_back(Msg{"assistant", "", ""});
        if (active_tab >= 0 && active_tab < (int)tabs.size()) stream_tab_id = tabs[(size_t)active_tab].id;
        if (stream_worker.joinable()) stream_worker.join();  // reap any prior worker before reassigning
        {
            std::lock_guard<std::mutex> lk(g_strm_mtx);
            g_strm_q.clear();  // drop undrained events from a previous stream
        }
        g_stream_running.store(true);
        redraw();
        // Run the blocking stream on a worker thread; it pushes normalized
        // events to the queue and the main loop drains them, so the UI keeps
        // rendering and reading keys while the agent is busy.
        if (!st.plan_mode) {  // Build: server-side agent loop (tools + workspace)
            std::vector<json> hist;
            for (std::size_t i = 0; i + 1 < st.history.size(); ++i) {
                const std::string role = st.history[i].value("role", std::string());
                if (role == "user" || role == "assistant")
                    hist.push_back({{"role", role}, {"content", st.history[i].value("content", std::string())}});
            }
            const std::string ws = std::filesystem::current_path().string();
            const int sess = (active_tab >= 0 && active_tab < (int)tabs.size())
                                 ? tabs[(size_t)active_tab].session_num : 0;
            const std::string sess_tag = (active_tab >= 0 && active_tab < (int)tabs.size())
                                             ? tabs[(size_t)active_tab].session_tag : std::string();
            stream_agent = true;
            stream_worker = std::thread([cfg = st.cfg, expanded, hist, ws, sess, sess_tag]() {
                const bool ok = agent_stream(cfg, expanded, ws,
                    [](const std::string& ev, const json& obj) { push_stream_event(ev, obj); },
                    hist, sess, sess_tag);
                g_stream_running.store(false);
                std::lock_guard<std::mutex> lk(g_strm_mtx);
                g_strm_q.push_back(StreamEv{"__done__", json{{"ok", ok}}});
            });
        } else {  // Plan: plain chat completions
            json msgs = json::array();
            if (!st.contexts.empty()) {
                std::string sys;
                for (const std::string& b : st.contexts) {
                    if (!sys.empty()) sys += "\n\n";
                    sys += b;
                }
                msgs.push_back({{"role", "system"}, {"content", sys}});
            }
            for (const json& m : st.history) msgs.push_back(m);
            json body = {{"messages", msgs}, {"stream", true}};
            if (!st.cfg.model.empty()) body["model"] = st.cfg.model;
            stream_agent = false;
            stream_worker = std::thread([cfg = st.cfg, body]() {
                const bool ok = chat_stream(cfg, body, [](const std::string&, const json& obj) {
                    json norm;
                    const json choices = obj.value("choices", json::array());
                    if (choices.is_array() && !choices.empty()) {
                        const json delta = choices[0].value("delta", json::object());
                        if (delta.contains("content")) norm["content"] = delta["content"];
                        if (delta.contains("reasoning_content"))
                            norm["reasoning"] = delta["reasoning_content"];
                    }
                    if (!norm.empty()) push_stream_event("delta", norm);
                    if (obj.contains("usage") && obj["usage"].is_object())
                        push_stream_event("usage", obj["usage"]);
                });
                g_stream_running.store(false);
                std::lock_guard<std::mutex> lk(g_strm_mtx);
                g_strm_q.push_back(StreamEv{"__done__", json{{"ok", ok}}});
            });
        }
    };

    while (!quit) {
        sz = term_size();  // refresh every tick; SIGWINCH's EINTR wakes us immediately on resize
        {
            // apply an AI-generated session title once it arrives (drop stale epochs)
            std::lock_guard<std::mutex> lk(g_title_mtx);
            if (g_title_ready) {
                g_title_ready = false;
                if (g_title_epoch == g_session_epoch.load() && !g_title_result.empty())
                    title = g_title_result;
            }
        }
        drain_stream();  // apply queued stream events; finalize when the worker is done
        draw();
        Key k;
        if (!read_key(k)) break;
        if (palette) {
            if (k.code == Key::Esc) palette = false;
            else if (k.code == Key::Up) pal_sel = (pal_sel + (int)pal_cmds.size() - 1) % (int)pal_cmds.size();
            else if (k.code == Key::Down) pal_sel = (pal_sel + 1) % (int)pal_cmds.size();
            else if (k.code == Key::Enter) {
                const std::string cmd = pal_cmds[pal_sel].second;
                palette = false;
                if (cmd == "new") { new_tab(); }
                else if (cmd == "exit") quit = true;
                else run_command(cmd, "");
            }
            continue;
        }
        if (renaming) {
            if (k.code == Key::Esc) {
                renaming = false;
            } else if (k.code == Key::Enter) {
                if (rename_idx >= 0 && rename_idx < (int)tabs.size()) {
                    tabs[(size_t)rename_idx].title =
                        rename_buf.empty() ? std::string("New session") : rename_buf;
                    if (rename_idx == active_tab) title = tabs[(size_t)rename_idx].title;
                }
                renaming = false;
            } else if (k.code == Key::Backspace) {
                if (!rename_buf.empty()) rename_buf.pop_back();
            } else if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
                rename_buf += k.ch;
            }
            continue;
        }
        if (ctx_open) {
            if (k.code == Key::Esc) {
                ctx_open = false;
            } else if (k.code == Key::Up) {
                ctx_sel = (ctx_sel + 3) % 4;
            } else if (k.code == Key::Down) {
                ctx_sel = (ctx_sel + 1) % 4;
            } else if (k.code == Key::Enter) {
                run_ctx_item(ctx_sel);
                ctx_open = false;
            } else if (k.code == Key::MouseDown) {
                if (k.my >= 2 && k.my < 6 && k.mx >= ctx_menu_x && k.mx < ctx_menu_x + ctx_menu_w)
                    run_ctx_item(k.my - 2);
                ctx_open = false;
            }
            continue;
        }
        if (k.code == Key::Char && k.ch == 3) {  // ctrl+c
            if (g_stream_running.load()) cancel_stream();
            else if (!st.input.empty()) { st.input.clear(); st.caret = 0; }
            else quit = true;
            continue;
        }
        if (k.code == Key::Esc && g_stream_running.load()) {  // esc interrupts generation, like opencode
            cancel_stream();
            continue;
        }
        if (k.code == Key::Char && k.ch == 4) {  // ctrl+d
            if (st.input.empty()) quit = true;
            continue;
        }
        if (k.code == Key::Char && k.ch == 16) { palette = true; pal_sel = 0; continue; }  // ctrl+p
        if (k.code == Key::ShiftTab) { st.plan_mode = !st.plan_mode; redraw(); continue; }
        if (k.code == Key::Char && k.ch == 12) { st.log.clear(); continue; }  // ctrl+l
        if (k.code == Key::Enter) { submit(); continue; }
        if (k.code == Key::Backspace && st.caret > 0) {
            st.input.erase(st.caret - 1, 1);
            --st.caret;
            continue;
        }
        if (k.code == Key::Delete && st.caret < st.input.size()) { st.input.erase(st.caret, 1); continue; }
        if (k.code == Key::Left && st.caret > 0) { --st.caret; continue; }
        if (k.code == Key::Right && st.caret < st.input.size()) { ++st.caret; continue; }
        if (k.code == Key::Home) { st.caret = 0; continue; }
        if (k.code == Key::End) { st.caret = st.input.size(); continue; }
        if (k.code == Key::Up) {
            if (!prompt_hist.empty()) {
                if (hist_idx == -1) { hist_draft = st.input; hist_idx = (int)prompt_hist.size() - 1; }
                else if (hist_idx > 0) --hist_idx;
                st.input = prompt_hist[hist_idx];
                st.caret = st.input.size();
            }
            continue;
        }
        if (k.code == Key::Down) {
            if (hist_idx != -1) {
                ++hist_idx;
                if (hist_idx >= (int)prompt_hist.size()) { hist_idx = -1; st.input = hist_draft; }
                else st.input = prompt_hist[hist_idx];
                st.caret = st.input.size();
            }
            continue;
        }
        if (k.code == Key::WheelUp) { scroll = std::min(scroll + 3, 1000); continue; }
        if (k.code == Key::WheelDown) { scroll = std::max(scroll - 3, 0); continue; }
        if (k.code == Key::MouseDown) {
            // click a "Thought" header to collapse/expand its reasoning
            for (const auto& row : thought_rows) {
                if (row.first == k.my && row.second >= 0 && row.second < (int)st.log.size()) {
                    st.log[(size_t)row.second].think_open = !st.log[(size_t)row.second].think_open;
                    break;
                }
            }
            // click an activity summary to collapse/expand its tool list
            for (const auto& row : activity_rows) {
                if (row.first == k.my && row.second >= 0 && row.second < (int)st.log.size()) {
                    st.log[(size_t)row.second].tools_open = !st.log[(size_t)row.second].tools_open;
                    break;
                }
            }
            // click the "[ copy ]" pill to copy that response to the clipboard
            for (const auto& row : copy_rows) {
                if (row[0] == k.my && k.mx >= row[1] && k.mx < row[2] &&
                    row[3] >= 0 && row[3] < (int)st.log.size()) {
                    copy_to_clipboard(st.log[(size_t)row[3]].text);
                    break;
                }
            }
            // click the "Jump to latest" row to scroll to the newest message
            if (jump_row >= 0 && k.my == jump_row) scroll = 0;
            // tab bar (row 1): × closes, label switches, "+" opens a new session
            if (k.my == 1) {
                if (k.mx >= plus_col - 1 && k.mx <= plus_col + 1) {
                    new_tab();
                } else {
                    bool closed = false;
                    for (const auto& ch : close_hits) {
                        if (k.mx >= ch[0] && k.mx < ch[1]) { close_tab(ch[2]); closed = true; break; }
                    }
                    if (!closed) {
                        for (const auto& th : tab_hits) {
                            if (k.mx >= th[0] && k.mx < th[1]) {
                                switch_tab(th[2]);
                                break;
                            }
                        }
                    }
                }
            }
            continue;
        }
        if (k.code == Key::MouseRightDown) {
            // right-click a tab → context menu (New Session / Rename / Copy ID / Close)
            if (k.my == 1) {
                for (const auto& th : tab_hits) {
                    if (k.mx >= th[0] && k.mx < th[1]) {
                        ctx_open = true;
                        ctx_tab = th[2];
                        ctx_sel = 0;
                        ctx_menu_x = std::max(1, std::min(k.mx - 2, sz.w - ctx_menu_w));
                        break;
                    }
                }
            }
            continue;
        }
        if (k.code == Key::PageUp) { scroll = std::min(scroll + 20, 1000); continue; }
        if (k.code == Key::PageDown) { scroll = std::max(scroll - 20, 0); continue; }
        if (k.code == Key::Paste) {
            // Bracketed paste carries the payload; Ctrl+V / Shift+V fetch the clipboard.
            // The payload becomes a composer chip ([Text] / [~Pasted N lines]) and
            // expands to the full text only when the prompt is submitted.
            std::string text = k.paste.empty() ? clipboard_paste() : k.paste;
            for (char& chr : text) if (chr == '\r') chr = '\n';
            if (!text.empty() && text.back() == '\n') text.pop_back();
            if (!text.empty()) {
                if (st.pastes.size() < 30) {
                    st.pastes.push_back(text);
                    st.input.insert(st.caret, 1, (char)paste_marker((int)st.pastes.size() - 1));
                    ++st.caret;
                } else {  // chip store full: fall back to inline text
                    st.input.insert(st.caret, text);
                    st.caret += text.size();
                }
            }
            continue;
        }
        if (k.code == Key::NewLine) {
            st.input.insert(st.caret, 1, '\n');
            ++st.caret;
            continue;
        }
        if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
            st.input.insert(st.caret, 1, k.ch);
            ++st.caret;
        }
    }
    // if we quit mid-stream, cancel the in-flight request and reap the worker
    if (stream_worker.joinable()) {
        cancel_stream();
        stream_worker.join();
    }
    // save all tabs; also keep a timestamped backup so --resume still works
    stash_current();
    // only non-empty sessions persist across restarts; empty ones are dropped
    std::vector<Tab> keep;
    int keep_active = -1;
    for (int i = 0; i < (int)tabs.size(); ++i) {
        if (tabs[i].log.empty()) continue;  // drop empty sessions
        if (i == active_tab) keep_active = (int)keep.size();
        keep.push_back(tabs[i]);
    }
    if (keep.empty()) { keep.push_back(Tab{}); keep_active = 0; }  // always leave one fresh tab
    else if (keep_active < 0) keep_active = (int)keep.size() - 1;  // active was empty → last kept
    save_tabs_json(keep, keep_active, session_seq);
    persist_session();
    if (g_title_thread.joinable()) g_title_thread.join();  // reap title worker (dtor would terminate)
    write(STDOUT_FILENO, "\033[2J\033[H", 7);
    return 0;
}

}  // namespace tui

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_sigint);
    g_color = isatty(STDOUT_FILENO) != 0;
    Config cfg = load_config();
    std::string prompt;
    std::string resume;
    bool headless_mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-p" || a == "--print") headless_mode = true;
        else if (a == "--url" && i + 1 < argc) cfg.url = argv[++i];
        else if (a == "--model" && i + 1 < argc) cfg.model = argv[++i];
        else if (a == "--print-completions") {
            const std::string shell =
                (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : "bash";
            if (shell == "zsh") {
                puts(R"ZSH(#compdef sophia
_arguments \
  '(-p --print)'{-p,--print}'[print mode]:prompt:' \
  '--url[server url]:url:' \
  '--model[model]:model:' \
  '--resume[resume session]:file:_files' \
  '(-h --help)'{-h,--help}'[show help]'
return 0)ZSH");
            } else {
                puts(R"BASH(# sophia code (sophiacode) bash completions
_sophia_complete() {
    local cur=""
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    COMPREPLY=( $(compgen -W "--print --print --url --model --resume --print-completions -h --help" -- "$cur") )
    return 0
}
complete -F _sophia_complete sophia)BASH");
            }
            return 0;
        }
        else if (a == "--resume") {
            resume = (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : latest_session();
        }
        else if (a == "-h" || a == "--help") {
            puts("usage: sophia [-p PROMPT] [--url URL] [--model NAME] [--resume [FILE]]\n"
                 "       sophia            interactive REPL (sophia code / sophiacode)");
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "sophia: unknown option %s\n", a.c_str());
            return 2;
        } else {
            prompt += (prompt.empty() ? "" : " ") + a;
        }
    }
    if (headless_mode) {
        if (prompt.empty()) {
            fprintf(stderr, "sophia: -p requires a prompt\n");
            return 2;
        }
        return headless(cfg, prompt);
    }
    const bool use_tui = !headless_mode && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO) &&
                         std::getenv("SOPHIA_NO_TUI") == nullptr;
    if (use_tui) return tui::run(cfg, resume);
    return repl(cfg, resume);
}