#include "tracking/json_io.hpp"
#include "tracking/tracker.hpp"
#include <algorithm>
#include <csignal>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef TRACKING_HAS_ZMQ
#include <zmq.hpp>
#endif

namespace {
volatile std::sig_atomic_t running=1;
void stop(int) { running=0; }
struct Options {
    std::string mode{"replay"}, input{"-"}, output{"-"}, config;
    std::string input_endpoint{"tcp://127.0.0.1:5555"}, output_endpoint{"tcp://127.0.0.1:5556"};
    std::string input_pattern{"sub"}, output_pattern{"pub"};
    int max_frames{}, faces{30}, benchmark_frames{1000}, appearance_dim{}, crowded{};
};
void help() {
    std::cout << "Attendance SG-4 tracker\n"
        "  attendance_tracker replay --input frames.jsonl --output tracks.jsonl [--config config/default.json]\n"
        "  attendance_tracker ipc [--input-endpoint tcp://127.0.0.1:5555] [--output-endpoint tcp://127.0.0.1:5556]\n"
        "      [--input-pattern sub|pull] [--output-pattern pub|push] [--max-frames N] [--output tracks.jsonl]\n"
        "  attendance_tracker benchmark [--faces 30] [--benchmark-frames 1000] [--appearance-dim 512] [--crowded 1]\n"
        "  replay fails on malformed input; ipc logs and skips malformed frames. Ctrl+C stops ipc.\n";
}
Options options(int argc,char** argv) {
    Options o;
    if(argc>1) o.mode=argv[1];
    if(o.mode=="--help" || o.mode=="-h") { help(); std::exit(0); }
    for(int i=2;i<argc;++i) {
        const std::string key=argv[i];
        if(key=="--help") { help(); std::exit(0); }
        if(i+1==argc) throw std::invalid_argument("missing value for "+key);
        const std::string val=argv[++i];
        auto number=[&]() { std::size_t used=0; int n=std::stoi(val,&used); if(used!=val.size() || n<0) throw std::invalid_argument("invalid value for "+key); return n; };
        if(key=="--input") o.input=val;
        else if(key=="--output") o.output=val;
        else if(key=="--config") o.config=val;
        else if(key=="--input-endpoint") o.input_endpoint=val;
        else if(key=="--output-endpoint") o.output_endpoint=val;
        else if(key=="--input-pattern") o.input_pattern=val;
        else if(key=="--output-pattern") o.output_pattern=val;
        else if(key=="--max-frames") o.max_frames=number();
        else if(key=="--faces") o.faces=number();
        else if(key=="--benchmark-frames") o.benchmark_frames=number();
        else if(key=="--appearance-dim") o.appearance_dim=number();
        else if(key=="--crowded") o.crowded=number();
        else throw std::invalid_argument("unknown option "+key);
    }
    if(o.mode!="replay" && o.mode!="ipc" && o.mode!="benchmark") throw std::invalid_argument("unknown mode "+o.mode);
    if(o.input_pattern!="sub" && o.input_pattern!="pull") throw std::invalid_argument("input pattern must be sub or pull");
    if(o.output_pattern!="pub" && o.output_pattern!="push") throw std::invalid_argument("output pattern must be pub or push");
    return o;
}
tracking::Config config(const std::string& path) {
    if(path.empty()) return {};
    std::ifstream file(path); if(!file) throw std::runtime_error("cannot open config: "+path);
    nlohmann::json j; file>>j; return tracking::parse_config(j);
}
void benchmark(const Options& o,const tracking::Config& c) {
    if(o.faces<1 || o.faces>c.max_detections || o.benchmark_frames<1 || o.benchmark_frames>1000000 || o.appearance_dim>4096 || o.crowded>1) throw std::invalid_argument("invalid benchmark size");
    tracking::Tracker tracker(c); std::vector<double> times;
    for(int f=0;f<o.benchmark_frames+100;++f) {
        tracking::Frame frame; frame.frame_id=f; frame.timestamp_ms=static_cast<std::int64_t>(f)*33;
        for(int i=0;i<o.faces;++i) {
            tracking::Detection d; d.bbox={double(o.crowded ? 0:i%16)*90+double(f%10)*0.1,double(o.crowded ? 0:i/16)*100,50,60}; d.quality=0.9; d.similarity=0.95;
            if(o.appearance_dim) { d.appearance.assign(o.appearance_dim,0.0); d.appearance[i%o.appearance_dim]=1.0; }
            d.student_id="S"+std::to_string(i); frame.detections.push_back(std::move(d));
        }
        const auto r=tracker.update(frame); if(f>=100) times.push_back(r.processing_ms);
    }
    std::sort(times.begin(),times.end()); double total=0; for(double t:times) total+=t;
    auto percentile=[&](double p) { return times[std::min(times.size()-1,static_cast<std::size_t>(p*(times.size()-1)))]; };
    std::cout << nlohmann::json({{"faces",o.faces},{"frames",o.benchmark_frames},{"appearance_dimensions",o.appearance_dim},{"crowded",bool(o.crowded)},{"mean_ms",total/times.size()},
        {"p50_ms",percentile(0.5)},{"p95_ms",percentile(0.95)},{"p99_ms",percentile(0.99)},{"core_fps",1000*times.size()/total},
        {"scope","tracker core only; excludes JSON, IPC, detection, recognition"}}).dump(2) << '\n';
}
}
int main(int argc,char** argv) {
    try {
        const auto o=options(argc,argv); const auto c=config(o.config);
        if(o.mode=="benchmark") { benchmark(o,c); return 0; }
        tracking::Tracker tracker(c);
        std::ofstream output_file; std::ostream* output=&std::cout;
        if(o.output!="-") { output_file.open(o.output); if(!output_file) throw std::runtime_error("cannot open output: "+o.output); output=&output_file; }
        int processed=0;
        if(o.mode=="replay") {
            std::ifstream input_file; std::istream* input=&std::cin;
            if(o.input!="-") { input_file.open(o.input); if(!input_file) throw std::runtime_error("cannot open input: "+o.input); input=&input_file; }
            std::string line; std::size_t line_number=0;
            while(std::getline(*input,line)) {
                ++line_number; if(line.empty()) continue;
                try { if(line.size()>4*1024*1024) throw std::invalid_argument("message exceeds 4 MiB");
                    *output << tracking::to_json(tracker.update(tracking::parse_frame(nlohmann::json::parse(line),c))).dump() << '\n';
                } catch(const std::exception& e) { throw std::runtime_error("line "+std::to_string(line_number)+": "+e.what()); }
                if(!*output) throw std::runtime_error("failed to write output");
                if(++processed==o.max_frames) break;
            }
            if(input->bad()) throw std::runtime_error("failed to read input");
        } else {
#ifdef TRACKING_HAS_ZMQ
            std::signal(SIGINT,stop); std::signal(SIGTERM,stop);
            zmq::context_t context(1);
            zmq::socket_t upstream(context,o.input_pattern=="sub" ? zmq::socket_type::sub : zmq::socket_type::pull);
            zmq::socket_t downstream(context,o.output_pattern=="pub" ? zmq::socket_type::pub : zmq::socket_type::push);
            upstream.set(zmq::sockopt::linger,0); downstream.set(zmq::sockopt::linger,0);
            // Bound per-peer message queues for the 8 GB deployment target.
            // Face embeddings can make each input message several MiB.
            upstream.set(zmq::sockopt::rcvhwm,16); upstream.set(zmq::sockopt::rcvtimeo,100);
            upstream.set(zmq::sockopt::maxmsgsize,std::int64_t(4*1024*1024));
            downstream.set(zmq::sockopt::sndhwm,16); downstream.set(zmq::sockopt::sndtimeo,2000);
            if(o.input_pattern=="sub") { upstream.set(zmq::sockopt::subscribe,""); upstream.connect(o.input_endpoint); }
            else upstream.bind(o.input_endpoint);
            downstream.bind(o.output_endpoint);
            std::cerr << "SG-4 ready: " << o.input_pattern << ' ' << o.input_endpoint << " -> " << o.output_pattern << ' ' << o.output_endpoint << '\n';
            while(running) {
                zmq::message_t message;
                try { if(!upstream.recv(message)) continue; } catch(const zmq::error_t& e) { if(!running || e.num()==EINTR) continue; throw; }
                if(upstream.get(zmq::sockopt::rcvmore)) {
                    while(upstream.get(zmq::sockopt::rcvmore)) {
                        if(!upstream.recv(message)) throw std::runtime_error("incomplete multipart input");
                    }
                    std::cerr << "Skipped multipart input; protocol requires one JSON message\n"; continue;
                }
                std::string serialized;
                try { serialized=tracking::to_json(tracker.update(tracking::parse_frame(nlohmann::json::parse(message.to_string()),c))).dump(); }
                catch(const std::exception& e) { std::cerr << "Skipped frame: " << e.what() << '\n'; continue; }
                if(!downstream.send(zmq::buffer(serialized))) throw std::runtime_error("downstream send timed out; check attendance consumer");
                *output << serialized << '\n'; output->flush();
                if(!*output) throw std::runtime_error("failed to write output");
                if(++processed==o.max_frames) break;
            }
#else
            throw std::runtime_error("ZeroMQ is disabled; rebuild with TRACKING_ENABLE_ZMQ=ON");
#endif
        }
        std::cerr << "Processed " << processed << " frames\n"; return 0;
    } catch(const std::exception& e) { std::cerr << "Error: " << e.what() << '\n'; return 1; }
}

