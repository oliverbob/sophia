// sophia code (sophiacode) — terminal client for the sophia agent server.
//
// Interactive REPL and headless (-p) mode against a sophia server's
// OpenAI-compatible API. Reuses the server-side agent loop for tool use
// via /v1/agent when /agent on is set.
#include <nlohmann/json.hpp>

#include "seppia/skills.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <array>
#include <csignal>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

namespace {

std::atomic<bool> g_cancel{false};

void on_sigint(int) { g_cancel.store(true); }

std::string trim(std::string s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string home_dir() {
    const char* h = std::getenv("HOME");
    return h ? h : ".";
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

Proc spawn_curl(const std::string& url, const std::string& body, bool stream) {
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
        execlp("curl", "curl", "-sN", "--connect-timeout", "5", "-m",
               stream ? "600" : "120", "-H", "Content-Type: application/json",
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
    stream_sse(p, on);
    const bool cancelled = g_cancel.load();
    reap(p);
    g_cancel.store(false);
    return !cancelled;
}

bool agent_stream(const Config& cfg, const std::string& task, const std::string& workspace,
                  const std::function<void(const std::string&, const json&)>& on) {
    json body = {{"task", task}, {"workspace", workspace}, {"max_turns", 16}};
    Proc p = spawn_curl(cfg.url + "/v1/agent", body.dump(), true);
    if (!p.fp) return false;
    stream_sse(p, on);
    const bool cancelled = g_cancel.load();
    reap(p);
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
    std::error_code ec;
    for (const auto& e :
         std::filesystem::directory_iterator(home_dir() + "/.local/share/sophia-code/sessions", ec)) {
        if (e.path().extension() != ".json") continue;
        const auto t = e.last_write_time(ec);
        if (ec || t <= best) continue;
        best = t;
        picked = e.path().string();
    }
    return picked;
}

bool g_color = false;

std::string md_dim(const std::string& s) { return g_color ? "\033[2m" + s + "\033[0m" : s; }
std::string md_bold(const std::string& s) { return g_color ? "\033[1m" + s + "\033[0m" : s; }
std::string md_ital(const std::string& s) { return g_color ? "\033[3m" + s + "\033[0m" : s; }

std::string md_inline(const std::string& s) {
    std::string out;
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '`') {
            const std::size_t j = s.find('`', i + 1);
            if (j != std::string::npos) {
                out += md_dim(s.substr(i + 1, j - i - 1));
                i = j + 1;
                continue;
            }
        } else if (c == '*' && i + 1 < s.size() && s[i + 1] == '*') {
            const std::size_t j = s.find("**", i + 2);
            if (j != std::string::npos) {
                out += md_bold(s.substr(i + 2, j - i - 2));
                i = j + 2;
                continue;
            }
        } else if (c == '*') {
            const std::size_t j = s.find('*', i + 1);
            if (j != std::string::npos) {
                out += md_ital(s.substr(i + 1, j - i - 1));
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
            out += md_bold(buf.substr(h)) + "\n";
        } else if (buf.rfind("> ", 0) == 0) {
            out += md_dim(buf) + "\n";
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

bool chat_oneshot(const Config& cfg, const json& body, std::string& answer) {
    Proc p = spawn_curl(cfg.url + "/v1/chat/completions", body.dump(), false);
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
                const std::string dir = home_dir() + "/.local/share/sophia-code/sessions";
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
        t.c_cc[VMIN] = 1;
        t.c_cc[VTIME] = 0;
        ok = (tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0);
    }
    ~Tty() {
        if (ok) tcsetattr(STDIN_FILENO, TCSANOW, &old);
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

struct Msg {
    std::string role;  // user | assistant | system | error
    std::string text;
    std::string meta;
};

struct State {
    Config cfg;
    std::vector<json> history;
    std::vector<Msg> log;
    std::vector<std::string> contexts;
    std::string input;
    std::size_t caret = 0;
    int scroll = 0;
    bool agent_mode = false;
    bool streaming = false;
    std::string title = "New session";
    long ctx_tokens = 0;
    long ctx_max = 1048576;
    std::string branch;
    std::string cwd;
};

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
                Enter, Backspace, Delete, Esc, Char } code = None;
    char ch = 0;
};

bool read_key(Key& k) {
    unsigned char c = 0;
    if (read(STDIN_FILENO, &c, 1) != 1) return false;
    if (c == 27) {
        unsigned char c2 = 0, c3 = 0;
        if (read(STDIN_FILENO, &c2, 1) != 1) { k.code = Key::None; return true; }
        if (c2 != '[' && c2 != 'O') { k.code = Key::Esc; return true; }
        if (read(STDIN_FILENO, &c3, 1) != 1) { k.code = Key::None; return true; }
        if (c2 == '[' && c3 == 'Z') { k.code = Key::ShiftTab; return true; }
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
    if (c == '\r' || c == '\n') { k.code = Key::Enter; return true; }
    if (c == 127 || c == 8) { k.code = Key::Backspace; return true; }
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
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█ █  ▀▀▄",
    "▀▀▀▄ █__█ █__█ █  █ █ █^^█",
    "▀▀▀▀ ▀▀▀▀ █▀▀▀ ▀  ▀ ▀ ▀▀▀▀",
};
static const char* k_logo_right[4] = {
    "             ▄     ",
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
    std::signal(SIGWINCH, on_winch);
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
    std::string title_candidate;
    if (!resume_path.empty()) {
        std::ifstream f(resume_path);
        json j;
        if (f && (f >> j) && j.is_object() && j.contains("messages") && j["messages"].is_array()) {
            st.history = j["messages"].get<std::vector<json>>();
            for (const json& m : st.history) {
                const std::string role = m.value("role", "?");
                st.log.push_back(Msg{role == "user" ? "user" : "assistant",
                                     m.value("content", std::string()), ""});
            }
            if (!st.log.empty()) title_candidate = st.log.front().text.substr(0, 40);
        }
    }
    std::string title = title_candidate.empty() ? "New session" : title_candidate;
    int scroll = 0;
    bool palette = false;
    int pal_sel = 0;
    bool quit = false;
    bool streaming = false;
    auto last_draw = std::chrono::steady_clock::now();
    Size sz = term_size();

    const std::vector<std::pair<std::string, std::string>> pal_cmds = {
        {"new session", "new"},     {"/help", "help"},
        {"/clear", "clear"},        {"/compact", "compact"},
        {"/models", "models"},      {"/status", "status"},
        {"/skills", "skills"},      {"/save", "save"},
        {"/agent", "agent"},        {"/exit", "exit"},
    };

    auto draw = [&]() {
        const int W = sz.w, H = sz.h;
        std::string o;
        o += "\033[2J\033[H";
        if (st.log.empty()) {
            // opencode-style welcome: centered wordmark, composer box, footer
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
            const bool have = !st.input.empty();
            const int innerw = have ? (int)cells(st.input, st.input.size())
                                : (int)cells(ph, ph.size());
            o += "\033[" + std::to_string(ctop) + ";1H" + std::string(cl, ' ') + C::panel +
                 C::red + "┃" + C::reset + C::panel + " " +
                 (have ? (std::string(C::text) + st.input) : (std::string(C::dim) + ph)) +
                 std::string((size_t)(cw - 2 - innerw > 0 ? cw - 2 - innerw : 0), ' ') + C::reset;
            o += "\033[" + std::to_string(ctop + 1) + ";1H" + std::string(cl + 2, ' ') +
                 std::string(C::red) + "Build" + C::reset + std::string(C::dim) + "  ·  " +
                 C::reset + std::string(C::text) +
                 (st.cfg.model.empty() ? "qwen4-dflash (seppia)" : st.cfg.model + " (seppia)") +
                 C::reset;
            // rail terminus + fade row into the background (opencode-style)
            o += "\033[" + std::to_string(ctop + 2) + ";1H" + std::string(cl, ' ') + C::red + "╹" +
                 std::string(C::dim) + seppia_repeat("▀", cw - 1 > 0 ? cw - 1 : 0) + C::reset;
            const std::string left = st.cwd + (st.branch.empty() ? "" : ":" + st.branch);
            const std::string right = "shift+tab agents   ctrl+p commands";
            o += "\033[" + std::to_string(H) + ";1H" + left;
            const int mid = (W - (int)left.size() - (int)right.size()) / 2;
            if (mid > 0) o += std::string((size_t)mid, ' ');
            o += right;
            // place the cursor in the composer so it's a real place to type
            o += "\033[" + std::to_string(ctop) + ";" +
                 std::to_string(cl + 2 + (have ? (int)cells(st.input, st.input.size()) : 0)) + "H";
            write(STDOUT_FILENO, o.data(), o.size());
            return;
        }
        const int body_h = H - 4;
        const int side_w = st.log.empty() ? 0 : 30;
        const int main_w = W - side_w - 1;
        std::vector<std::string> lines;
        for (const Msg& m : st.log) {
            if (m.role == "user") {
                for (auto& l : wrap(strip_md(m.text), main_w - 3))
                    lines.push_back(std::string(C::secondary) + "▎ " + C::reset +
                                    std::string(C::text) + l + C::reset);
                lines.push_back("");
            } else {
                for (auto& l : wrap(strip_md(m.text), main_w - 2))
                    lines.push_back(color_line(l));
                if (!m.meta.empty())
                    lines.push_back(std::string(C::orange) + m.meta + C::reset);
                lines.push_back("");
            }
        }
        const size_t start = lines.size() > (size_t)body_h + (size_t)scroll
                                 ? lines.size() - (size_t)body_h - (size_t)scroll : 0;
        std::vector<std::string> side;
        if (side_w > 0) {
            for (auto& l : wrap(title, side_w - 2)) side.push_back(std::string(C::text) + l + C::reset);
            side.push_back("");
            side.push_back(std::string(C::dim) + "Context" + C::reset);
            side.push_back(fmt_commas(st.ctx_tokens) + " tokens");
            if (st.ctx_max > 0)
                side.push_back(std::to_string(st.ctx_tokens * 100 / st.ctx_max) + "% used");
        }
        for (int r = 1; r <= H; ++r) {
            o += "\033[" + std::to_string(r) + ";1H";
            if (r == 1) {
                o += std::string(C::dim) + "  ● " + C::text + title + C::dim + "   + new session" + C::reset;
            } else if (r <= 1 + body_h) {
                const int i = r - 2;
                const size_t li = start + (size_t)i;
                if (li < lines.size()) o += lines[li];
                else if (st.log.empty()) {
                    const int lstart = 2 + (body_h - 7) / 2;
                    if (r >= lstart && r < lstart + 5) {
                        const std::string ln = logo_row(r - lstart);
                        const int w = (int)cells(ln, ln.size());
                        const int pad = (W - w) / 2;
                        o += std::string(pad > 0 ? pad : 0, ' ') + std::string(C::pix_light) + ln + C::reset;
                    } else if (r == lstart + 5) {
                        const std::string tag = "terminal agent for the seppia engine";
                        const int pad = (W - (int)tag.size()) / 2;
                        o += std::string(pad > 0 ? pad : 0, ' ') + std::string(C::dim) + tag + C::reset;
                    }
                }
                if (side_w > 0 && i < (int)side.size()) {
                    int pad = side_w - (int)side[i].size();
                    if (pad < 0) pad = 0;
                    o += "\033[" + std::to_string(W - side_w + 1) + "G" + std::string(C::panel) +
                         side[i] + std::string((size_t)pad, ' ') + C::reset;
                }
            } else if (r == H - 2) {
                o += std::string(C::panel) + C::primary + "▌" + C::reset + C::panel + " ";
                if (st.input.empty())
                    o += std::string(C::dim) + "Ask anything…  \"Fix a TODO in the codebase\"" + C::reset;
                else
                    o += st.input;
            } else if (r == H - 1) {
                o += " " + std::string(C::primary) + (st.agent_mode ? "Agent" : "Build") + C::reset +
                     std::string(C::dim) + "  ·  " + C::reset +
                     (st.cfg.model.empty() ? "qwen4-dflash (seppia)" : st.cfg.model + " (seppia)");
            } else if (r == H) {
                const std::string left = st.cwd + (st.branch.empty() ? "" : ":" + st.branch);
                const std::string right = "shift+tab agents   ctrl+p commands";
                const std::string usage = st.ctx_tokens > 0
                                              ? fmt_short(st.ctx_tokens) + " (" +
                                                    std::to_string(st.ctx_tokens * 100 / st.ctx_max) + "%)"
                                              : "";
                o += left;
                const int mid = (W - (int)left.size() - (int)right.size() - (int)usage.size()) / 2;
                if (mid > 0) o += std::string((size_t)mid, ' ');
                o += usage;
                if (mid > 0) o += std::string((size_t)mid, ' ');
                o += right;
            }
        }
        if (palette) {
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
        o += "\033[" + std::to_string(H - 2) + ";" +
             std::to_string(3 + (int)cells(st.input, st.caret)) + "H";
        write(STDOUT_FILENO, o.data(), o.size());
    };

    auto redraw = [&]() {
        last_draw = std::chrono::steady_clock::now();
        draw();
    };

    // slash-command handling shared with palette
    auto run_command = [&](const std::string& name, const std::string& arg) -> bool {
        if (name == "exit" || name == "quit" || name == "q") { quit = true; return true; }
        std::string out;
        if (name == "help") out = "commands: /help /clear /model /models /status /agent /compact /skills /save /add /exit";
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
        } else if (name == "agent") {
            st.agent_mode = (arg == "on") ? true : (arg == "off" ? false : !st.agent_mode);
            out = std::string("agent mode: ") + (st.agent_mode ? "on" : "off");
        } else if (name == "skills") {
            const auto found = seppia::skills::load_skills(
                seppia::skills::default_dirs(std::filesystem::current_path()));
            if (found.empty()) out = "no skills found";
            else for (const auto& s : found) out += "  " + s.name + "  " + s.description + "\n";
        } else if (name == "save") {
            const std::string dir = home + "/.local/share/sophia-code/sessions";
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

    auto submit = [&]() {
        std::string raw = st.input;
        st.input.clear();
        st.caret = 0;
        scroll = 0;
        if (raw.empty()) return;
        if (raw[0] == '/') {
            const std::string cmd = trim(raw.substr(1));
            const std::size_t sp = cmd.find(' ');
            const std::string name = sp == std::string::npos ? cmd : cmd.substr(0, sp);
            const std::string arg = sp == std::string::npos ? "" : trim(cmd.substr(sp + 1));
            if (name == "new") { st.history.clear(); st.log.clear(); st.contexts.clear(); title = "New session"; }
            else run_command(name, arg);
            redraw();
            return;
        }
        if (title == "New session") title = trim(raw.substr(0, 40));
        st.log.push_back(Msg{"user", raw, ""});
        const std::string expanded = expand_mentions(raw);
        st.history.push_back({{"role", "user"}, {"content", expanded}});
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
        st.log.push_back(Msg{"assistant", "", ""});
        streaming = true;
        redraw();
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = chat_stream(st.cfg, body, [&](const std::string&, const json& obj) {
            const json choices = obj.value("choices", json::array());
            if (choices.is_array() && !choices.empty()) {
                const std::string piece =
                    choices[0].value("delta", json::object()).value("content", std::string());
                if (!piece.empty()) st.log.back().text += piece;
            }
            if (obj.contains("usage") && obj["usage"].is_object())
                st.ctx_tokens = obj["usage"].value("total_tokens", st.ctx_tokens);
            const auto now = std::chrono::steady_clock::now();
            if (now - last_draw > std::chrono::milliseconds(50)) redraw();
        });
        streaming = false;
        const std::chrono::duration<double> el = std::chrono::steady_clock::now() - t0;
        const long gen = (long)st.log.back().text.size() / 4;
        char meta[128];
        snprintf(meta, sizeof(meta), "%s · %s · %.0fs · %.1f tok/s",
                 st.agent_mode ? "Agent" : "Build",
                 st.cfg.model.empty() ? "server default" : st.cfg.model.c_str(), el.count(),
                 el.count() > 0 ? gen / el.count() : 0.0);
        st.log.back().meta = meta;
        if (gen > 0) {
            st.ctx_tokens += (long)(expanded.size() / 4) + gen;
            st.history.push_back({{"role", "assistant"}, {"content", st.log.back().text}});
        }
        if (!ok) {
            if (st.log.back().text.empty())
                st.log.back().text = "could not reach server (is the sophia server running?)";
            else
                st.log.push_back(Msg{"error", "(interrupted)", ""});
        }
        redraw();
    };

    while (!quit) {
        if (g_winch.exchange(false)) sz = term_size();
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
                if (cmd == "new") { st.history.clear(); st.log.clear(); st.contexts.clear(); title = "New session"; }
                else if (cmd == "exit") quit = true;
                else run_command(cmd, "");
            }
            continue;
        }
        if (k.code == Key::Char && k.ch == 3) {  // ctrl+c
            if (streaming) g_cancel.store(true);
            else if (!st.input.empty()) { st.input.clear(); st.caret = 0; }
            else quit = true;
            continue;
        }
        if (k.code == Key::Char && k.ch == 4) {  // ctrl+d
            if (st.input.empty()) quit = true;
            continue;
        }
        if (k.code == Key::Char && k.ch == 16) { palette = true; pal_sel = 0; continue; }  // ctrl+p
        if (k.code == Key::ShiftTab) { st.agent_mode = !st.agent_mode; redraw(); continue; }
        if (k.code == Key::Char && k.ch == 12) { st.log.clear(); continue; }  // ctrl+l
        if (streaming) continue;  // ignore keys mid-stream except ctrl+c (handled above)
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
        if (k.code == Key::Up) { scroll = std::min(scroll + 3, 1000); continue; }
        if (k.code == Key::Down) { scroll = std::max(scroll - 3, 0); continue; }
        if (k.code == Key::PageUp) { scroll = std::min(scroll + 20, 1000); continue; }
        if (k.code == Key::PageDown) { scroll = std::max(scroll - 20, 0); continue; }
        if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
            st.input.insert(st.caret, 1, k.ch);
            ++st.caret;
        }
    }
    // save session on exit
    if (!st.history.empty()) {
        const std::string dir = home + "/.local/share/sophia-code/sessions";
        std::filesystem::create_directories(dir, ec);
        const std::string path =
            dir + "/" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json";
        std::ofstream f(path);
        if (f) f << json{{"url", st.cfg.url}, {"messages", st.history}}.dump(2);
    }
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