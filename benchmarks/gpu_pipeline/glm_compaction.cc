// Read-only Linux companion to glm_device_pulse. Run separately from inference.
// g++ -O2 -std=c++17 glm_compaction.cc -o compact
// ./compact "$(pgrep -x kcompactd0)" 140 > compact.csv
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
using namespace std::chrono;

static long long now_us() {
  return duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  unsigned pid, duration;
  if (!(std::istringstream(argv[1]) >> pid) ||
      !(std::istringstream(argv[2]) >> duration) || !duration || duration > 600) return 2;
  std::string base = "/proc/" + std::to_string(pid);
  std::string name;
  if (!(std::ifstream(base + "/comm") >> name) || name != "kcompactd0") return 3;
  std::cout << "start_us,end_us,run_ns,scanned,free_scanned,migrated,failed,wakes,free_pages,order9_pages\n";
  auto next = steady_clock::now(), end = next + seconds(duration);
  while (steady_clock::now() < end) {
    long long start = now_us(), run, scanned=-1, free_scanned=-1, migrated=-1, failed=-1, wakes=-1;
    if (!(std::ifstream(base + "/schedstat") >> run)) return 4;
    std::ifstream vm("/proc/vmstat");
    long long v;
    while (vm >> name >> v) {
      if (name=="compact_daemon_migrate_scanned") scanned=v;
      if (name=="compact_daemon_free_scanned") free_scanned=v;
      if (name=="pgmigrate_success") migrated=v;
      if (name=="pgmigrate_fail") failed=v;
      if (name=="compact_daemon_wake") wakes=v;
    }
    // Normal zone, pages in buddy blocks of at least order 9. Both test
    // machines use 4 KiB pages and 2 MiB PMD huge pages.
    std::ifstream buddy("/proc/buddyinfo");
    long long total=0, high=0;
    while (std::getline(buddy,name)) {
      std::istringstream line(name);
      std::string zone;
      if (!(line >> zone >> zone >> zone >> zone) || zone!="Normal") continue;
      for (int order=0;line >> v;++order) {
        total += v << order;
        if (order>=9) high += v << order;
      }
    }
    if (!total || scanned<0 || free_scanned<0 || migrated<0 || failed<0 || wakes<0) return 5;
    std::cout << start << ',' << now_us() << ',' << run << ',' << scanned << ','
              << free_scanned << ',' << migrated << ',' << failed << ',' << wakes
              << ',' << total << ',' << high << '\n';
    next += milliseconds(20);
    std::this_thread::sleep_until(next);
  }
}
