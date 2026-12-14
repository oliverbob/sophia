// sophia_harness — OpenAI-compatible harness proxy.
//
// Serves /v1/chat/completions and /v1/models by forwarding to an upstream
// OpenAI-compatible API (e.g. ollama) over plain HTTP, streaming the SSE back
// to the caller, and appending a final harness event with generation details
// (first-byte / total latency, upstream usage). Used by run.sh when no local
// model weights are present: the harness itself holds no model; every request
// names the model it wants in the OpenAI `model` field.
#include <httplib.h>

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

namespace {

using json = nlohmann::json;
using clock = std::chrono::steady_clock;

std::atomic<int> g_active{0};

struct ActiveGuard {
    std::atomic<int>& n;
    ~ActiveGuard() { --n; }
};

std::string load_web_ui() {
    std::string paths[3];
    if (const char* dir = std::getenv("SEPPIA_WEB_DIR")) paths[0] = std::string(dir) + "/index.html";
    paths[1] = "web/index.html";
    paths[2] = "index.html";
    for (const std::string& path : paths) {
        if (path.empty()) continue;
        std::ifstream f(path, std::ios::binary);
        if (!f) continue;
        std::ostringstream buf;
        buf << f.rdbuf();
        return buf.str();
    }
    return {};
}

struct State {
    FILE* pipe = nullptr;
    std::string tpl;
    clock::time_point start{};
    bool first_byte = false;
    double first_byte_ms = -1.0;
    json usage = json::object();
};

// Spawn `curl -sN` against the upstream and hand back the read end.
FILE* open_upstream_stream(const std::string& upstream_base, const std::string& body_path,
                           const std::string& auth) {
    std::string cmd = "curl -sN -H 'Content-Type: application/json'";
    if (!auth.empty()) cmd += " -H 'Authorization: Bearer " + auth + "'";
    cmd += " --data-binary @" + body_path + " '" + upstream_base + "/chat/completions'";
    return popen(cmd.c_str(), "r");
}

std::string read_all(FILE* f) {
    std::string out;
    char buf[16384];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    return out;
}

// Scan SSE lines for the last embedded usage object.
void scan_usage(State* st, const char* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (data[i] != '{') continue;
        size_t j = i;
        int depth = 0;
        bool in_str = false, esc = false;
        for (; j < len; ++j) {
            char c = data[j];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        if (depth != 0 || j >= len) continue;
        std::string obj(data + i, j - i + 1);
        if (obj.find("\"usage\"") == std::string::npos) continue;
        try {
            json parsed = json::parse(obj);
            if (parsed.contains("usage") && parsed["usage"].is_object())
                st->usage = parsed["usage"];
        } catch (...) {}
        i = j;
    }
}

void handle_chat(const httplib::Request& req, httplib::Response& res, const std::string& upstream,
                 const std::string& default_model, const std::string& auth) {
    json body;
    try {
        body = json::parse(req.body.empty() ? std::string("{}") : req.body);
    } catch (...) {
        res.status = 400;
        res.set_content("{\"error\":\"bad json\"}", "application/json");
        return;
    }
    if (body.contains("model") && !body["model"].get<std::string>().empty()) {
        // caller chose the model via the api
    } else if (!default_model.empty()) {
        body["model"] = default_model;
    } else {
        res.status = 400;
        res.set_content("{\"error\":\"no model: set 'model' in the request or --model\"}",
                        "application/json");
        return;
    }

    char tpl[] = "/tmp/sophia-harness-XXXXXX";
    int tfd = mkstemp(tpl);
    if (tfd < 0) {
        res.status = 500;
        res.set_content("{\"error\":\"mkstemp failed\"}", "application/json");
        return;
    }
    std::string body_str = body.dump();
    if (write(tfd, body_str.data(), body_str.size()) < 0) {}
    close(tfd);
    FILE* pipe = open_upstream_stream(upstream, tpl, auth);
    if (!pipe) {
        res.status = 502;
        res.set_content("{\"error\":\"upstream spawn failed\"}", "application/json");
        return;
    }

    auto state = std::make_shared<State>();
    state->pipe = pipe;
    state->tpl = tpl;
    state->start = clock::now();

    res.set_header("Cache-Control", "no-cache");
    auto guard = std::make_shared<ActiveGuard>(ActiveGuard{g_active});
    res.set_content_provider(
        "text/event-stream",
        [state, guard](size_t, httplib::DataSink& sink) {
            std::string line;
            while (line.size() < 4096) {
                int c = std::fgetc(state->pipe);
                if (c == EOF) break;
                line.push_back(static_cast<char>(c));
                if (c == '\n') break;
            }
            if (line.empty()) {
                std::remove(state->tpl.c_str());
                double total_ms = std::chrono::duration<double, std::milli>(
                                      clock::now() - state->start).count();
                json detail = {{"first_byte_ms", state->first_byte_ms},
                               {"total_ms", total_ms},
                               {"usage", state->usage}};
                std::string tail = "data: {\"harness\":" + detail.dump() + "}\n\n";
                sink.write(tail.data(), tail.size());
                sink.done();
                return false;
            }
            if (!state->first_byte) {
                state->first_byte = true;
                state->first_byte_ms = std::chrono::duration<double, std::milli>(
                                           clock::now() - state->start).count();
            }
            scan_usage(state.get(), line.data(), line.size());
            return sink.write(line.data(), line.size());
        });
}

}  // namespace

int main(int argc, char** argv) {
    std::string upstream = "http://127.0.0.1:11434/v1";
    std::string default_model;
    std::string host = "127.0.0.1";
    int port = 8004;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "sophia_harness: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--upstream") upstream = next("--upstream");
        else if (a == "--model") default_model = next("--model");
        else if (a == "--host") host = next("--host");
        else if (a == "--port") port = std::atoi(next("--port").c_str());
        else if (a == "-h" || a == "--help") {
            std::printf("usage: sophia_harness [--upstream URL] [--model NAME] [--host H] [--port N]\n");
            return 0;
        }
    }

    const std::string ui_html = load_web_ui();
    httplib::Server svr;

    svr.Get("/", [&](const httplib::Request&, httplib::Response& res) {
        if (!ui_html.empty()) {
            res.set_content(ui_html, "text/html; charset=utf-8");
            return;
        }
        res.set_content("{\"harness\":true,\"upstream\":\"" + upstream + "\"}", "application/json");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\",\"harness\":true,\"upstream\":\"" + upstream + "\"}",
                        "application/json");
    });

    svr.Get("/v1/stats", [&](const httplib::Request&, httplib::Response& res) {
        json stats = {{"model", default_model.empty() ? std::string("harness") : default_model},
                      {"has_vision", false},
                      {"queue", {{"running", g_active.load()}, {"waiting", 0}}}};
        res.set_content(stats.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        std::string cmd = "curl -sS '" + upstream + "/models'";
        FILE* f = popen(cmd.c_str(), "r");
        std::string out = f ? read_all(f) : std::string();
        if (f) pclose(f);
        if (out.empty()) {
            res.status = 502;
            res.set_content("{\"error\":\"upstream models fetch failed\"}", "application/json");
            return;
        }
        res.set_content(out, "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        handle_chat(req, res, upstream, default_model,
                    req.get_header_value("Authorization"));
    });

    std::fprintf(stderr, "[harness] serving on %s:%d, upstream %s\n", host.c_str(), port,
                 upstream.c_str());
    if (!svr.listen(host.c_str(), port)) {
        std::fprintf(stderr, "[harness] listen failed on %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}