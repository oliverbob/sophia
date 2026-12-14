// sophia code (sophiacode) — terminal client for the sophia agent server.
//
// Interactive REPL and headless (-p) mode against a sophia server's
// OpenAI-compatible API. Reuses the server-side agent loop for tool use
// via /v1/agent when /agent on is set.
#include <nlohmann/json.hpp>

#include "seppia/skills.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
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
    return repl(cfg, resume);
}