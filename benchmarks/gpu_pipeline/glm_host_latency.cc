// Optional companion to glm_device_pulse latency mode on a UMA host.
// g++ -O3 -std=c++17 glm_host_latency.cc -o host-latency
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace std::chrono;

struct Ring {
  static constexpr unsigned stride = 32;
  std::vector<unsigned> data;
  unsigned pos = 0;
  explicit Ring(unsigned lines) : data(lines * stride) {
    for(unsigned i = 0; i < lines; ++i)
      data[i * stride] = ((1664525u * i + 1013904223u) & (lines - 1)) * stride;
  }
  long long sample() {
    // Keep successive starts moving through the big ring. The checksum
    // makes the entire dependency chain live across sampling intervals.
    const volatile unsigned *ptr = data.data();
    auto start = Clock::now();
    for (int j = 0; j < 4096; ++j) pos = ptr[pos];
    return duration_cast<nanoseconds>(Clock::now()-start).count();
  }
};

// Counterbalance position within a cycle. A single core stays busy with
// the same dependent read loop in both active arms. Only the footprint
// changes. No clock controls, device IO or system configuration changes.
static void contrast(Ring &small, Ring &large) {
  constexpr int order[][3]={{0,1,2},{1,2,0},{2,0,1},{0,2,1},{2,1,0},{1,0,2}};
  puts("begin_us,end_us,mode,count,checksum");
  for(auto &cycle:order) for(int mode:cycle) {
    auto wall=[](){return (long long)duration_cast<microseconds>(
      system_clock::now().time_since_epoch()).count();};
    auto end=Clock::now()+seconds(5);
    auto begin=wall();
    unsigned n=0;
    if(!mode) std::this_thread::sleep_until(end);
    else while(Clock::now()<end) {
      (mode==1?small:large).sample();
      ++n;
    }
    printf("%lld,%lld,%d,%u,%u\n",begin,wall(),mode,n,large.pos);
    fflush(stdout);
  }
}

int main(int argc,char **argv) {
  bool phased = argc == 2 && std::string(argv[1]) == "contrast";
  int seconds_to_run = phased ? 90 : argc == 2 ? std::atoi(argv[1]) : 0;
  if (seconds_to_run < 1 || seconds_to_run > 600) return 2;
  Ring small(128), large(1u<<21);
  if (phased) { contrast(small,large); return 0; }
  auto end = Clock::now() + seconds(seconds_to_run);
  puts("host_us,small_ns_4096,large_ns_4096,end_index");
  while (Clock::now() < end) {
    auto t = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
    auto a = small.sample(), b = large.sample();
    printf("%lld,%lld,%lld,%u\n",(long long)t,a,b,large.pos);
    std::this_thread::sleep_for(milliseconds(4));
  }
}
