#include "tracking/tracker.hpp"
#include "tracking/hungarian.hpp"
#include "tracking/json_io.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
void check(bool ok,const std::string& message) { if(!ok) throw std::runtime_error(message); }
template<class F> void rejects(F f) { bool rejected=false; try { f(); } catch(const std::exception&) { rejected=true; } check(rejected,"expected rejection"); }
tracking::Detection detection(double x,std::optional<std::string> id=std::string("A"),double quality=0.9,double similarity=0.95,std::vector<double> appearance={}) {
    return {{x,100,40,50},quality,std::move(id),similarity,std::move(appearance)};
}
tracking::Frame frame(int i,std::vector<tracking::Detection> detections) { return {1,"test",i,i*33,std::move(detections)}; }
tracking::Result settle(tracking::Tracker& t,int count=10) { tracking::Result r; for(int i=0;i<count;++i) r=t.update(frame(i,{detection(100+i)})); return r; }
tracking::Config reentry(const std::string& algorithm,int window_ms=60000) {
    tracking::Config c; c.association_algorithm=algorithm; c.reentry_window_ms=window_ms; return c;
}
// Confirms A, then runs empty frames through a 6.3 s absence that expires the
// track in both profiles (and makes the observation identity stale first).
void leave(tracking::Tracker& t) {
    for(int i=0;i<10;++i) t.update(frame(i,{detection(100+i,"A",0.9,0.95,{1,0})}));
    for(int i=10;i<200;++i) t.update(frame(i,{}));
}
// Re-entry hit (1-based) on which the returning face is first confirmed, 0 if never.
int confirmed_hit(tracking::Tracker& t,const std::function<tracking::Detection(int)>& returning,const std::string& expected="A") {
    for(int i=0;i<10;++i) {
        const auto r=t.update(frame(200+i,{returning(i)}));
        check(r.tracks.size()==1 && r.tracks[0].track_id==2,"re-entry reused or fragmented a track ID");
        if(r.tracks[0].student_id) { check(*r.tracks[0].student_id==expected,"re-entry confirmed the wrong identity"); return i+1; }
    }
    return 0;
}
}
int main() {
    int failures=0,passed=0;
    auto test=[&](const char* name,const std::function<void()>& body) { try { body(); ++passed; std::cout<<"PASS "<<name<<'\n'; } catch(const std::exception& e) { ++failures; std::cerr<<"FAIL "<<name<<": "<<e.what()<<'\n'; } };
    test("Hungarian optimal assignment",[] { check(tracking::assign({{0.5,0.1},{0.2,0.7}},0.8)==std::vector<int>({1,0}),"wrong global optimum"); });
    test("Hungarian gates before solving",[] { check(tracking::assign({{0.1,0.4},{0.4,0.51}},0.5)==std::vector<int>({1,0}),"invalid edge stole valid pair"); });
    test("Hungarian rectangular and forbidden",[] {
        check(tracking::assign({{0.2},{0.1},{INFINITY}},0.8)==std::vector<int>({-1,0,-1}),"rectangular mismatch");
        check(tracking::assign({{},{}},0.8)==std::vector<int>({-1,-1}),"zero detections");
        check(tracking::assign({},0.8).empty(),"zero tracks"); rejects([] { tracking::assign({{0.1},{}},0.8); });
    });
    test("Hungarian agrees with exhaustive search",[] {
        std::mt19937 generator(7); std::uniform_real_distribution<double> random(0,1);
        for(int trial=0;trial<100;++trial) {
            std::vector<std::vector<double>> costs(4,std::vector<double>(3)); for(auto& row:costs) for(auto& c:row) c=random(generator);
            int best_count=-1; double best_cost=INFINITY;
            std::function<void(int,int,double,int)> visit=[&](int row,int mask,double total,int count) {
                if(row==4) { if(count>best_count || (count==best_count && total<best_cost)) { best_count=count; best_cost=total; } return; }
                visit(row+1,mask,total,count); for(int j=0;j<3;++j) if(!(mask&(1<<j)) && costs[row][j]<=0.6) visit(row+1,mask|(1<<j),total+costs[row][j],count+1);
            }; visit(0,0,0,0);
            const auto a=tracking::assign(costs,0.6); double total=0; int count=0; for(int i=0;i<4;++i) if(a[i]>=0) { ++count; total+=costs[i][a[i]]; }
            check(count==best_count && std::abs(total-best_cost)<1e-8,"assignment differs from brute force");
        }
    });
    test("IoU geometry",[] { check(std::abs(tracking::intersection_over_union({0,0,10,10},{5,0,10,10})-1.0/3)<1e-10,"IoU"); });
    test("Tentative to confirmed identity",[] {
        tracking::Tracker t; auto r=t.update(frame(0,{detection(100)})); check(r.tracks[0].state=="tentative" && !r.tracks[0].student_id,"premature confirmation");
        for(int i=1;i<5;++i) r=t.update(frame(i,{detection(100+i)}));
        check(r.tracks.size()==1 && r.tracks[0].student_id=="A" && r.tracks[0].frames_seen==5,"identity not confirmed");
    });
    test("Unknown and missing recognition stay pending",[] {
        tracking::Tracker t; tracking::Result r;
        for(int i=0;i<20;++i) r=t.update(frame(i,{detection(100,"UNKNOWN"),detection(300,std::nullopt)}));
        check(r.tracks.size()==2,"lost stationary tracks"); for(const auto& x:r.tracks) check(!x.student_id && x.confidence==0,"forced enrollment");
    });
    test("Low quality and low similarity cannot enroll",[] {
        tracking::Tracker t; tracking::Result r;
        for(int i=0;i<20;++i) r=t.update(frame(i,{detection(100,"A",0.1),detection(300,"B",0.9,0.2)}));
        for(const auto& x:r.tracks) check(!x.student_id,"unreliable vote confirmed");
    });
    test("Conflicting votes remain pending",[] {
        tracking::Tracker t; tracking::Result r; for(int i=0;i<30;++i) r=t.update(frame(i,{detection(100,i%2 ? "A" : "B")}));
        check(!r.tracks[0].student_id,"conflicting identity locked");
    });
    test("Unknown evidence lowers confidence",[] {
        tracking::Tracker t; tracking::Result r; for(int i=0;i<30;++i) r=t.update(frame(i,{detection(100,i%2 ? "A" : "UNKNOWN")}));
        check(!r.tracks[0].student_id,"unknown evidence ignored");
    });
    test("One erroneous recognition preserves identity",[] {
        tracking::Tracker t; const auto r=settle(t); const auto next=t.update(frame(10,{detection(110,"B")}));
        check(next.tracks[0].track_id==r.tracks[0].track_id && next.tracks[0].student_id=="A","single error switched identity");
    });
    test("Sustained conflict revokes then reconfirms",[] {
        tracking::Tracker t; settle(t); tracking::Result r;
        for(int i=10;i<14;++i) r=t.update(frame(i,{detection(100+i,"B")}));
        check(!r.tracks[0].student_id,"stale identity survived contradictions");
        for(int i=14;i<50;++i) r=t.update(frame(i,{detection(114,"B")}));
        check(r.tracks[0].student_id=="B","new reliable identity never confirmed");
    });
    test("Duplicate student identity has one owner",[] {
        tracking::Tracker t; tracking::Result r; for(int i=0;i<10;++i) r=t.update(frame(i,{detection(100),detection(300)}));
        check(r.tracks.size()==2,"two tracks required"); int owners=0; for(const auto& x:r.tracks) owners+=x.student_id=="A";
        check(owners==1,"duplicate identity ownership");
    });
    test("Short occlusion preserves ID and observed count",[] {
        tracking::Tracker t; const auto before=settle(t); auto r=t.update(frame(10,{}));
        check(r.tracks[0].state=="lost" && !r.tracks[0].observed && r.tracks[0].frames_seen==10,"predicted frames counted as observations");
        for(int i=11;i<17;++i) r=t.update(frame(i,{})); r=t.update(frame(17,{detection(117)}));
        check(r.tracks.size()==1 && r.tracks[0].track_id==before.tracks[0].track_id && r.tracks[0].frames_seen==11,"occlusion fragmented track");
    });
    test("Long absence expires and reentry gets fresh track",[] {
        tracking::Tracker t; const auto before=settle(t); auto f=frame(50,{detection(110)}); f.timestamp_ms=2000;
        auto r=t.update(f); check(r.deleted_track_ids==std::vector<std::uint64_t>({before.tracks[0].track_id}),"missing deletion event");
        check(r.tracks[0].track_id!=before.tracks[0].track_id && !r.tracks[0].student_id,"stale identity reused");
    });
    test("Elapsed time expires even without many frames",[] {
        tracking::Tracker t; settle(t); auto f=frame(10,{}); f.timestamp_ms=2000; const auto r=t.update(f); check(r.tracks.empty() && r.deleted_track_ids.size()==1,"wall-clock age ignored");
    });
    test("Tentative tracks expire quickly",[] { tracking::Tracker t; t.update(frame(0,{detection(100)})); t.update(frame(1,{})); check(t.update(frame(2,{})).tracks.empty(),"tentative ghost retained"); });
    test("Crossing detections retain track identities",[] {
        tracking::Tracker t; std::uint64_t a=0,b=0; tracking::Result r;
        for(int i=0;i<130;++i) {
            std::vector<tracking::Detection> ds={detection(100+2*i,"A",0.9,0.95,{1,0}),detection(360-2*i,"B",0.9,0.95,{0,1})};
            if(i%2) std::reverse(ds.begin(),ds.end()); r=t.update(frame(i,ds));
            check(r.tracks.size()==2,"crossing created a fragment");
            for(const auto& x:r.tracks) if(x.student_id) {
                auto& id=*x.student_id=="A" ? a:b; if(!id) id=x.track_id; check(id==x.track_id,"track identity switched");
                const double truth=*x.student_id=="A" ? 100+2*i:360-2*i; check(std::abs(x.bbox.x-truth)<3,"identity follows wrong person");
            }
        }
        check(a && b && a!=b,"identities never confirmed");
    });
    test("Motion gate rejects distant detections",[] { tracking::Tracker t; settle(t); const auto r=t.update(frame(10,{detection(5000,"B")})); check(r.tracks.size()==2 && !r.tracks[0].observed,"teleport matched"); });
    test("Low quality appearance falls back to geometry",[] {
        tracking::Tracker t; t.update(frame(0,{detection(100,"A",0.9,0.95,{1,0})}));
        const auto r=t.update(frame(1,{detection(101,"B",0.1,0.95,{0,1})}));
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && r.tracks[0].frames_seen==2,"unreliable appearance fragmented geometry");
    });
    test("Bad frame is rejected without state changes",[] {
        tracking::Tracker t; settle(t); auto bad=frame(10,{detection(110)}); bad.detections[0].quality=1.2; rejects([&] { t.update(bad); });
        const auto r=t.update(frame(10,{detection(110)})); check(r.tracks[0].frames_seen==11,"invalid input mutated state");
        rejects([&] { t.update(frame(10,{})); }); auto changed=frame(11,{}); changed.stream_id="other"; rejects([&] { t.update(changed); });
    });
    test("Embedding dimensions validated atomically",[] {
        tracking::Tracker t; t.update(frame(0,{detection(100,"A",0.9,0.95,{1,0})}));
        rejects([&] { t.update(frame(1,{detection(100,"A",0.9,0.95,{1,0,0})})); });
        rejects([&] { t.update(frame(1,{detection(100,"A",0.9,0.95,{0,0})})); });
        check(t.update(frame(1,{detection(100,"A",0.9,0.95,{1,0})})).tracks[0].frames_seen==2,"bad embedding mutated state");
    });
    test("Capacity remains bounded",[] { tracking::Config c; c.max_tracks=2; tracking::Tracker t(c); const auto r=t.update(frame(0,{detection(100),detection(300),detection(500)})); check(r.tracks.size()==2,"track capacity exceeded"); });
    test("Appearance bridges disjoint short occlusion",[] {
        tracking::Tracker t; tracking::Result r;
        for(int i=0;i<10;++i) { auto d=detection(100,"A",0.9,0.95,{1,0}); d.bbox.width=32; r=t.update(frame(i,{d})); }
        for(int i=10;i<39;++i) r=t.update(frame(i,{}));
        auto d=detection(134,"A",0.9,0.95,{1,0}); d.bbox.width=32; r=t.update(frame(39,{d}));
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && r.tracks[0].student_id=="A","compatible recovery fragmented track");
    });
    test("Disjoint recovery requires reliable strong appearance",[] {
        for(int variant=0;variant<3;++variant) {
            tracking::Tracker t; tracking::Result r;
            for(int i=0;i<10;++i) { auto d=detection(100,"A",0.9,0.95,{1,0}); d.bbox.width=32; t.update(frame(i,{d})); }
            for(int i=10;i<39;++i) t.update(frame(i,{}));
            auto d=detection(134,"A",variant==0 ? 0.1:0.9,0.95,variant==1 ? std::vector<double>{}:std::vector<double>{0.5,std::sqrt(0.75)});
            d.bbox.width=32; r=t.update(frame(39,{d}));
            check(r.tracks.size()==2 && !r.tracks[0].observed,"unreliable recovery stole track");
        }
    });
    test("Strong appearance cannot bypass motion gate",[] {
        tracking::Tracker t;
        for(int i=0;i<10;++i) t.update(frame(i,{detection(100,"A",0.9,0.95,{1,0})}));
        const auto r=t.update(frame(10,{detection(5000,"A",0.9,0.95,{1,0})}));
        check(r.tracks.size()==2 && !r.tracks[0].observed,"appearance allowed teleport");
    });
    test("Lost tracks yield capacity to fresh observations",[] {
        tracking::Config c; c.max_tracks=2; tracking::Tracker t(c);
        for(int i=0;i<6;++i) t.update(frame(i,{detection(100,"A"),detection(300,"B")}));
        const auto r=t.update(frame(6,{detection(1500,"C"),detection(1700,"D")}));
        check(r.tracks.size()==2 && r.tracks[0].observed && r.tracks[1].observed,"lost tracks blocked new detections");
        check(r.deleted_track_ids==std::vector<std::uint64_t>({1,2}),"capacity eviction missing deletion events");
        check(r.tracks[0].track_id==3 && r.tracks[1].track_id==4 && !r.tracks[0].student_id,"eviction reused stale identity");
    });
    test("Capacity eviction preserves matched current tracks",[] {
        tracking::Config c; c.max_tracks=2; tracking::Tracker t(c);
        for(int i=0;i<6;++i) t.update(frame(i,{detection(100,"A"),detection(300,"B")}));
        const auto r=t.update(frame(6,{detection(100,"A"),detection(1700,"D")}));
        check(r.tracks[0].track_id==1 && r.tracks[0].student_id=="A" && r.tracks[0].frames_seen==7,"evicted a current observation");
        check(r.deleted_track_ids==std::vector<std::uint64_t>({2}) && r.tracks[1].observed,"wrong lost track evicted");
    });
    test("Recovery gate configuration is bounded",[] {
        rejects([] { tracking::parse_config({{"max_recovery_appearance_distance",0.8}}); });
        rejects([] { tracking::parse_config({{"max_recovery_appearance_distance",-0.1}}); });
    });
    test("Low FPS disjoint startup learns motion and identity",[] {
        tracking::Tracker t; tracking::Result r;
        for(int i=0;i<16;++i) {
            auto f=frame(i,{detection(100+i*40,"A",0.9,0.95,{1,0})}); f.timestamp_ms=i*250;
            r=t.update(f); check(r.tracks.size()==1 && r.tracks[0].track_id==1 && r.tracks[0].frames_seen==static_cast<std::uint64_t>(i+1),"low FPS initialization fragmented");
        }
        check(r.tracks[0].student_id=="A","low FPS identity never confirmed");
    });
    test("Disjoint startup cannot use absent or contradictory appearance",[] {
        for(bool contradictory:{false,true}) {
            tracking::Tracker t; t.update(frame(0,{detection(100,"A",0.9,0.95,{1,0})}));
            auto f=frame(1,{detection(140,"A",0.9,0.95,contradictory ? std::vector<double>{0,1}:std::vector<double>{})}); f.timestamp_ms=250;
            const auto r=t.update(f); check(r.tracks.size()==2 && !r.tracks[0].observed,"unsafe disjoint startup matched");
        }
    });
    test("Motion covariance follows image scale",[] {
        tracking::Tracker small,large;
        for(int i=0;i<100;++i) {
            const double x=100+i*2+std::sin(i*1.7)*1.5;
            auto a=detection(x,std::nullopt); a.bbox.height=64;
            auto b=a; b.bbox.x*=8; b.bbox.y*=8; b.bbox.width*=8; b.bbox.height*=8;
            const bool missing=i>=40 && i<47;
            const auto r=small.update(frame(i,missing ? std::vector<tracking::Detection>{}:std::vector<tracking::Detection>{a}));
            const auto s=large.update(frame(i,missing ? std::vector<tracking::Detection>{}:std::vector<tracking::Detection>{b}));
            check(r.tracks.size()==1 && s.tracks.size()==1,"scale fragmented motion track");
            check(r.tracks[0].track_id==1 && s.tracks[0].track_id==1,"scale changed identity association");
            check(std::abs(r.tracks[0].bbox.x-s.tracks[0].bbox.x/8)<1e-7,"scale changed Kalman correction");
            check(!r.tracks[0].student_id && !s.tracks[0].student_id,"geometry created a student identity");
        }
    });
    test("Legacy covariance remains configurable",[] {
        const auto c=tracking::parse_config({{"noise_reference_height",0}});
        check(c.noise_reference_height==0,"legacy noise setting lost");
        rejects([] { tracking::parse_config({{"noise_reference_height",-1}}); });
        rejects([] { tracking::parse_config({{"noise_reference_height",INFINITY}}); });
    });
    test("Config rejects unsafe values and misspelled keys",[] {
        rejects([] { tracking::parse_config({{"vote_window",2},{"min_identity_votes",5}}); });
        rejects([] { tracking::parse_config({{"confirmation_ratio",0.5}}); });
        rejects([] { tracking::parse_config({{"max_age_farmes",3}}); });
        rejects([] { tracking::parse_config({{"max_age_frames",3.5}}); });
    });
    test("Wire contract round trip and malformed data",[] {
        nlohmann::json j={{"schema_version",1},{"stream_id","test"},{"frame_id",0},{"timestamp_ms",0},{"detections",nlohmann::json::array({
            {{"bbox",{{"x",100},{"y",100},{"width",40},{"height",50}}},{"quality",0.9},{"student_id","A"},{"similarity",0.95}}})}};
        tracking::Tracker t; const auto r=tracking::to_json(t.update(tracking::parse_frame(j,{})));
        check(r["tracks"][0]["student_id"].is_null() && r["tracks"][0]["track_id"]==1,"wire fields");
        auto bad=j; bad["frame_id"]=0.5; rejects([&] { tracking::parse_frame(bad,{}); });
        bad=j; bad["schema_version"]=2; rejects([&] { tracking::parse_frame(bad,{}); });
        bad=j; bad["detections"][0]["bbox"]["width"]=0; rejects([&] { tracking::parse_frame(bad,{}); });
        bad=j; bad["unexpected"]=1; rejects([&] { tracking::parse_frame(bad,{}); });
    });
    test("Reset starts fresh session without reusing track IDs",[] {
        tracking::Tracker t; const auto before=settle(t); t.reset(); const auto r=t.update(frame(0,{detection(100)}));
        check(r.tracks[0].track_id>before.tracks[0].track_id && !r.tracks[0].student_id,"reset reused identity");
    });
    test("Algorithm selection preserves legacy and validates observation settings",[] {
        check(tracking::parse_config(nlohmann::json::object()).association_algorithm=="legacy","old configuration changed algorithm");
        check(tracking::parse_config({{"association_algorithm","observation"}}).association_algorithm=="observation","selection ignored");
        rejects([] { tracking::parse_config({{"association_algorithm","other"}}); });
        rejects([] { tracking::parse_config({{"observation_noise_fraction",0}}); });
        rejects([] { tracking::parse_config({{"identity_max_idle_ms",0}}); });
    });
    test("Observation tracking tolerates stationary head and box jitter without embeddings",[] {
        tracking::Config c;c.association_algorithm="observation";tracking::Tracker t(c);
        for(int i=0;i<240;++i) {
            auto d=detection(0,std::nullopt,0);d.bbox.width=350+70*std::sin(i*1.3);d.bbox.height=450+90*std::sin(i*1.1);
            d.bbox.x=800-d.bbox.width/2+20*std::sin(i*0.9);d.bbox.y=350-d.bbox.height/2+20*std::cos(i*0.7);
            auto f=frame(i,{d});f.timestamp_ms=i*90;
            auto r=t.update(f);check(r.tracks.size()==1 && r.tracks[0].track_id==1,"stationary face fragmented");
            check(tracking::intersection_over_union(r.tracks[0].bbox,d.bbox)>0.999999,"display box lags current observation");
            check(!r.tracks[0].student_id,"low-quality geometry invented identity");
        }
    });
    test("Observation recovery tolerates turn after short occlusion without virtual hits",[] {
        tracking::Config c;c.association_algorithm="observation";tracking::Tracker t(c);tracking::Result r;
        for(int i=0;i<8;++i) r=t.update(frame(i,{detection(100+i*3,std::nullopt,0)}));
        const auto hits=r.tracks[0].frames_seen;
        for(int i=8;i<17;++i) {r=t.update(frame(i,{}));check(!r.tracks[0].observed && r.tracks[0].frames_seen==hits,"prediction counted");}
        r=t.update(frame(17,{detection(117,std::nullopt,0)}));
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && r.tracks[0].frames_seen==hits+1,"stopped motion did not recover");
    });
    test("Observation appearance veto survives geometric recovery",[] {
        tracking::Config c;c.association_algorithm="observation";tracking::Tracker t(c);
        for(int i=0;i<7;++i)t.update(frame(i,{detection(100,"A",0.9,0.95,{1,0})}));
        t.update(frame(7,{}));const auto r=t.update(frame(8,{detection(100,"B",0.9,0.95,{0,1})}));
        check(r.tracks.size()==2 && !r.tracks[0].observed && r.tracks[1].track_id==2,"contradictory person took old track");
        check(!r.tracks[1].student_id,"new person inherited old identity");
    });
    test("Observation confirmed identity expires while geometry remains",[] {
        tracking::Config c;c.association_algorithm="observation";c.identity_max_idle_ms=200;tracking::Tracker t(c);
        auto r=settle(t);check(r.tracks[0].student_id=="A","initial identity absent");
        for(int i=10;i<25;++i)r=t.update(frame(i,{detection(110,std::nullopt,0)}));
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && !r.tracks[0].student_id && r.tracks[0].confidence==0,"cached identity persisted without evidence");
        for(int i=25;i<30;++i)r=t.update(frame(i,{detection(110,"A")}));
        check(r.tracks[0].student_id=="A","fresh votes did not reconfirm");
    });
    test("Observation crosses identified people with distinct appearance",[] {
        tracking::Config c;c.association_algorithm="observation";tracking::Tracker t(c);
        for(int i=0;i<80;++i) {
            auto a=detection(100+i*3,"A",0.9,0.95,{1,0}),b=detection(340-i*3,"B",0.9,0.95,{0,1});
            const auto r=t.update(frame(i,i%2 ? std::vector<tracking::Detection>{b,a}:std::vector<tracking::Detection>{a,b}));
            check(r.tracks.size()==2,"crossing fragmented");
            for(const auto& o:r.tracks)if(i>=5)check(o.student_id==(o.track_id==1 ? "A":"B"),"crossing switched identity");
        }
    });
    test("Observation late reentry starts a new track",[] {
        tracking::Config c;c.association_algorithm="observation";tracking::Tracker t(c);settle(t);
        auto f=frame(100,{detection(110,std::nullopt,0)});f.timestamp_ms=4000;
        const auto r=t.update(f);check(r.tracks.size()==1 && r.tracks[0].track_id==2 && !r.tracks[0].student_id,"expired track reused identity");
    });
    test("Observation absent geometry cannot revive a remote track",[] {
        tracking::Config c;c.association_algorithm="observation";tracking::Tracker t(c);
        for(int i=0;i<5;++i)t.update(frame(i,{detection(100,std::nullopt,0)}));
        t.update(frame(5,{}));const auto r=t.update(frame(6,{detection(600,std::nullopt,0)}));
        check(r.tracks.size()==2 && !r.tracks[0].observed && r.tracks[1].track_id==2,"unbounded recovery matched remote face");
    });
    test("Re-entry memory restores identity after one fresh agreement",[] {
        for(const char* algorithm:{"legacy","observation"}) for(int window:{0,60000}) {
            tracking::Tracker t(reentry(algorithm,window)); leave(t);
            const int hit=confirmed_hit(t,[](int) { return detection(300,"A",0.9,0.95,{1,0}); });
            check(hit==(window ? 3:5),"unexpected re-entry confirmation latency");
        }
    });
    test("Re-entry memory helps when recognition is sparse",[] {
        for(const char* algorithm:{"legacy","observation"}) for(int window:{0,60000}) {
            tracking::Tracker t(reentry(algorithm,window)); leave(t);
            // Recognition and its embedding arrive only on every fourth hit.
            const int hit=confirmed_hit(t,[](int i) {
                return i%4==3 ? detection(300,"A",0.9,0.95,{1,0}) : detection(300,std::nullopt,0.9,0);
            });
            check(hit==(window ? 4:0),"sparse recognition did not use re-entry memory");
        }
    });
    test("Re-entry memory needs fresh agreeing recognition",[] {
        for(const char* algorithm:{"legacy","observation"}) {
            tracking::Tracker t(reentry(algorithm)); leave(t);
            // Skipped recognition keeps the memory pending; a reliable B discards it.
            const int hit=confirmed_hit(t,[](int i) {
                return i<4 ? detection(300,std::nullopt,0.9,0,{1,0}) : detection(300,"B",0.9,0.95,{1,0});
            },"B");
            check(hit==9,"inherited evidence outvoted fresh recognition");
        }
    });
    test("Re-entry memory cannot outvote fresh unknown evidence",[] {
        for(const char* algorithm:{"legacy","observation"}) {
            tracking::Tracker t(reentry(algorithm)); leave(t);
            check(confirmed_hit(t,[](int) { return detection(300,"A",0.9,0.95,{1,0}); })==3,"memory not used");
            // Four inherited + three fresh A votes: two fresh UNKNOWN votes must
            // still drop the ratio below 0.8, as for a track's own evidence.
            tracking::Result r;
            for(int i=0;i<2;++i) r=t.update(frame(210+i,{detection(300,"UNKNOWN",0.9,0.2,{1,0})}));
            check(!r.tracks[0].student_id,"inherited evidence kept identity against fresh rejection");
        }
    });
    test("Re-entry memory rejects contradictory appearance",[] {
        for(const char* algorithm:{"legacy","observation"}) {
            tracking::Tracker t(reentry(algorithm)); leave(t);
            check(confirmed_hit(t,[](int) { return detection(300,"A",0.9,0.95,{0,1}); })==5,"different appearance inherited evidence");
        }
    });
    test("Re-entry memory expires and stays bounded",[] {
        for(const char* algorithm:{"legacy","observation"}) {
            tracking::Tracker t(reentry(algorithm,1000)); leave(t);
            check(confirmed_hit(t,[](int) { return detection(300,"A",0.9,0.95,{1,0}); })==5,"expired memory was used");
        }
        auto c=reentry("legacy"); c.max_reentry_records=1; tracking::Tracker t(c); tracking::Result r;
        for(int i=0;i<10;++i) t.update(frame(i,{detection(100,"A",0.9,0.95,{1,0}),detection(500,"B",0.9,0.95,{0,1})}));
        for(int i=10;i<200;++i) t.update(frame(i,{}));
        int a=0,b=0;
        for(int i=0;i<6;++i) {
            r=t.update(frame(200+i,{detection(100,"A",0.9,0.95,{1,0}),detection(500,"B",0.9,0.95,{0,1})}));
            check(r.tracks.size()==2,"re-entry fragmented");
            for(const auto& x:r.tracks) if(x.student_id) { auto& hit=*x.student_id=="A" ? a:b; if(!hit) hit=i+1; }
        }
        check(a==5 && b==3,"memory bound kept the wrong record");
    });
    test("Re-entry configuration is disabled by default and bounded",[] {
        check(tracking::parse_config(nlohmann::json::object()).reentry_window_ms==0,"re-entry enabled by default");
        check(tracking::parse_config({{"reentry_window_ms",30000},{"max_reentry_records",8},{"reentry_appearance_distance",0.2}}).max_reentry_records==8,"re-entry settings ignored");
        rejects([] { tracking::parse_config({{"reentry_window_ms",-1}}); });
        rejects([] { tracking::parse_config({{"reentry_window_ms",600001}}); });
        rejects([] { tracking::parse_config({{"max_reentry_records",0}}); });
        rejects([] { tracking::parse_config({{"reentry_appearance_distance",0.7}}); });
        rejects([] { tracking::parse_config({{"reentry_appearance_distance",-0.1}}); });
    });
    test("Classroom unknown penalty tolerates uncertainty but retains identity gates",[] {
        check(tracking::parse_config(nlohmann::json::object()).unknown_vote_weight==1.,"legacy unknown penalty changed");
        rejects([] { tracking::parse_config({{"unknown_vote_weight",-0.1}}); });
        rejects([] { tracking::parse_config({{"unknown_vote_weight",1.1}}); });
        tracking::Config c;c.association_algorithm="observation";c.min_vote_similarity=.45;
        c.min_identity_votes=10;c.confirmation_ratio=.85;c.unknown_vote_weight=.1;
        tracking::Tracker t(c);tracking::Result r;
        for(int i=0;i<60;++i)r=t.update(frame(i,{detection(100,i%4==0 ? "UNKNOWN":"A",.9,.5)}));
        check(r.tracks[0].student_id=="A" && r.tracks[0].confidence>=.85,"intermittent uncertainty prevented consistent identity");
        for(int i=60;i<64;++i)r=t.update(frame(i,{detection(100,"B",.9,.5)}));
        check(!r.tracks[0].student_id,"lower unknown penalty weakened conflict revocation");
        tracking::Tracker pending(c);
        for(int i=0;i<60;++i)r=pending.update(frame(i,{detection(100,i%2 ? "A":"B",.9,.5)}));
        check(!r.tracks[0].student_id,"conflicting names confirmed");
        tracking::Tracker stale(c);
        for(int i=0;i<20;++i)r=stale.update(frame(i,{detection(100,"A",.9,.5)}));
        for(int i=20;i<100;++i)r=stale.update(frame(i,{detection(100,"UNKNOWN",.9,.2)}));
        check(!r.tracks[0].student_id,"unknown penalty retained stale identity");
    });
    test("Component assignment matches exhaustive search on sparse gates",[] {
        std::mt19937 generator(11); std::uniform_real_distribution<double> random(0,1);
        for(int trial=0;trial<400;++trial) {
            const int rows=1+trial%6,cols=1+(trial/6)%6;
            std::vector<std::vector<double>> costs(rows,std::vector<double>(cols));
            for(auto& row:costs) for(auto& c:row) c=random(generator)<0.45 ? random(generator)*0.8 : INFINITY;
            int best_count=-1; double best_cost=INFINITY;
            std::function<void(int,int,double,int)> visit=[&](int row,int mask,double total,int count) {
                if(row==rows) { if(count>best_count || (count==best_count && total<best_cost-1e-12)) { best_count=count; best_cost=total; } return; }
                visit(row+1,mask,total,count);
                for(int j=0;j<cols;++j) if(!(mask&(1<<j)) && costs[row][j]<=0.6) visit(row+1,mask|(1<<j),total+costs[row][j],count+1);
            }; visit(0,0,0,0);
            const auto a=tracking::assign(costs,0.6); double total=0; int count=0; std::vector<int> taken(cols,0);
            for(int i=0;i<rows;++i) if(a[i]>=0) { check(costs[i][a[i]]<=0.6 && !taken[a[i]]++,"invalid or duplicate edge"); ++count; total+=costs[i][a[i]]; }
            check(count==best_count && std::abs(total-best_cost)<1e-8,"component solve differs from brute force");
        }
    });
    auto seated=[](std::int64_t i,double x,std::optional<std::string> id=std::nullopt) {
        tracking::Frame f=frame(static_cast<int>(i),{detection(x+(i%3)*0.5,std::move(id),id ? 0.9:0.0)}); return f; };
    auto empty_frame=[](std::int64_t i) { return frame(static_cast<int>(i),{}); };
    tracking::Config retention; retention.association_algorithm="observation"; retention.max_age_ms=3000; retention.max_age_frames=60;
    retention.max_tentative_misses=3; retention.max_lost_stationary_ms=10000;
    test("Stationary retention keeps a seated track through a long head-down gap",[&] {
        tracking::Tracker t(retention); tracking::Result r;
        for(int i=0;i<30;++i) r=t.update(seated(i,100));
        check(r.tracks.size()==1 && r.tracks[0].state=="confirmed","seated track not established");
        for(int i=30;i<30+180;++i) { r=t.update(empty_frame(i)); check(r.deleted_track_ids.empty(),"seated track expired before retention limit"); }
        check(r.tracks.size()==1 && r.tracks[0].state=="lost" && !r.tracks[0].observed,"retained track should be lost/unobserved");
        r=t.update(seated(210,101));
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && r.tracks[0].observed && r.tracks[0].frames_seen==31,"seated student did not resume original track");
    });
    test("Stationary retention never carries identity across the gap",[&] {
        tracking::Tracker t(retention); tracking::Result r;
        for(int i=0;i<30;++i) r=t.update(seated(i,100,"A"));
        check(r.tracks[0].student_id=="A","identity not confirmed");
        for(int i=30;i<150;++i) r=t.update(empty_frame(i));
        r=t.update(seated(150,100,std::nullopt));
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && !r.tracks[0].student_id && r.tracks[0].confidence==0,"stale identity survived retention");
    });
    test("Stationary retention resumes only at the last real position",[&] {
        tracking::Tracker t(retention); tracking::Result r;
        for(int i=0;i<30;++i) r=t.update(seated(i,100));
        for(int i=30;i<130;++i) r=t.update(empty_frame(i));
        r=t.update(seated(130,160));
        check(r.tracks.size()==2 && !r.tracks[0].observed && r.tracks[1].track_id==2,"retained track jumped to a neighbouring seat");
    });
    test("Moving tracks are not retained beyond max_age",[&] {
        tracking::Tracker t(retention); tracking::Result r;
        for(int i=0;i<30;++i) r=t.update(frame(i,{detection(100+i*6,std::nullopt,0)}));
        bool deleted=false;
        for(int i=30;i<130 && !deleted;++i) { r=t.update(empty_frame(i)); deleted=!r.deleted_track_ids.empty(); }
        check(deleted && r.tracks.empty(),"walking person retained like a seated one");
    });
    test("Stationary retention is opt-in and validated",[] {
        check(tracking::parse_config(nlohmann::json::object()).max_lost_stationary_ms==0,"retention enabled by default");
        rejects([] { tracking::parse_config({{"max_lost_stationary_ms",5000}}); });                       // legacy algorithm
        rejects([] { tracking::parse_config({{"association_algorithm","observation"},{"max_lost_stationary_ms",1000}}); }); // < max_age_ms
        rejects([] { tracking::parse_config({{"association_algorithm","observation"},{"max_lost_stationary_ms",5000},{"stationary_max_motion",0}}); });
        check(tracking::parse_config({{"association_algorithm","observation"},{"max_lost_stationary_ms",8000}}).max_lost_stationary_ms==8000,"valid retention rejected");
    });
    test("Observation gating measures elapsed time at the current frame",[] {
        // 2 FPS pipeline (frame skipping): a face moving 0.75 box widths per
        // sample is plausible over 0.5 s. With moderate (not strong) appearance
        // agreement the center-distance bound applies; measuring elapsed time
        // at the previous frame treated the step as instantaneous and split it.
        tracking::Config c; c.association_algorithm="observation"; tracking::Tracker t(c); tracking::Result r;
        for(int i=0;i<8;++i) {
            tracking::Frame f=frame(i,{detection(100+i*30,"UNKNOWN",0.9,0.3,i ? std::vector<double>{0.7,0.714}:std::vector<double>{1,0})});
            f.timestamp_ms=i*500; r=t.update(f);
        }
        check(r.tracks.size()==1 && r.tracks[0].track_id==1 && r.tracks[0].frames_seen==8,"low-FPS motion fragmented the track");
    });
    tracking::Config waiver; waiver.association_algorithm="observation"; waiver.appearance_veto_overlap=0.5;
    test("Same-place waiver keeps a seated face with unstable embeddings on one track",[&] {
        tracking::Tracker plain([] { tracking::Config c; c.association_algorithm="observation"; return c; }()), t(waiver);
        tracking::Result a,b;
        for(int i=0;i<40;++i) {
            // Adjacent-frame embeddings of one low-resolution face, cosine distance 1 apart.
            const std::vector<double> e=i%2 ? std::vector<double>{0,1}:std::vector<double>{1,0};
            a=plain.update(frame(i,{detection(100+(i%3)*0.5,"UNKNOWN",0.9,0.3,e)}));
            b=t.update(frame(i,{detection(100+(i%3)*0.5,"UNKNOWN",0.9,0.3,e)}));
        }
        check(a.tracks.back().track_id>1,"control: hard veto should fragment this input");
        check(b.tracks.size()==1 && b.tracks[0].track_id==1 && b.tracks[0].frames_seen==40,"seated face fragmented despite waiver");
    });
    test("Same-place waiver keeps the veto for a recognised different student",[&] {
        tracking::Tracker t(waiver);
        for(int i=0;i<7;++i)t.update(frame(i,{detection(100,"A",0.9,0.95,{1,0})}));
        t.update(frame(7,{}));const auto r=t.update(frame(8,{detection(100,"B",0.9,0.95,{0,1})}));
        check(r.tracks.size()==2 && !r.tracks[0].observed && r.tracks[1].track_id==2 && !r.tracks[1].student_id,"recognised rival took the seat's track");
    });
    test("Same-place waiver expires with identity freshness",[&] {
        tracking::Config c=waiver; c.identity_max_idle_ms=300; tracking::Tracker t(c);
        for(int i=0;i<7;++i)t.update(frame(i,{detection(100,std::nullopt,0.9,0,{1,0})}));
        for(int i=7;i<17;++i)t.update(frame(i,{}));   // 330 ms without the face
        const auto r=t.update(frame(17,{detection(100,"UNKNOWN",0.9,0.3,{0,1})}));
        check(r.tracks.size()==2 && r.tracks[1].track_id==2,"waiver bridged a stale gap");
    });
    test("Same-place waiver preserves identities through a crossing",[&] {
        tracking::Tracker t(waiver);
        for(int i=0;i<80;++i) {
            auto a=detection(100+i*3,"A",0.9,0.95,{1,0}),b=detection(340-i*3,"B",0.9,0.95,{0,1});
            const auto r=t.update(frame(i,i%2 ? std::vector<tracking::Detection>{b,a}:std::vector<tracking::Detection>{a,b}));
            check(r.tracks.size()==2,"crossing fragmented");
            for(const auto& o:r.tracks) if(i>=5) {
                check(o.student_id==(o.track_id==1 ? "A":"B"),"crossing switched identity");
                check(std::abs(o.bbox.x-(o.track_id==1 ? 100+i*3:340-i*3))<3,"box followed the other person");
            }
        }
    });
    test("Same-place waiver is opt-in and validated",[] {
        check(tracking::parse_config(nlohmann::json::object()).appearance_veto_overlap==0,"waiver enabled by default");
        rejects([] { tracking::parse_config({{"appearance_veto_overlap",0.5}}); });                       // legacy algorithm
        rejects([] { tracking::parse_config({{"association_algorithm","observation"},{"appearance_veto_overlap",0.1}}); });
        rejects([] { tracking::parse_config({{"association_algorithm","observation"},{"appearance_veto_overlap",1.5}}); });
    });
    std::cout<<passed<<" passed, "<<failures<<" failed\n"; return failures ? 1:0;
}
