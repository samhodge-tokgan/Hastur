// Copyright the Hastur authors.
// SPDX-License-Identifier: LicenseRef-SAM-License
//
// Sam3TrackCheckpoint: what is saved comes back bit for bit, and a damaged or cut-off file is refused. No models:
//   track_checkpoint_validate <scratch dir>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>

#include "Sam3TrackCheckpoint.h"

using hastur::Sam3TrackCheckpoint;
using Obj = hastur::Sam3MultiTracker::ObjState;
using Frame = hastur::Sam3MultiTracker::Frame;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
std::vector<float> floats(size_t n, float seed) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = std::sin(seed + static_cast<float>(i) * 0.37f);
  if (n > 3) { v[0] = -0.f; v[1] = std::numeric_limits<float>::quiet_NaN(); v[2] = 1e-42f; }
  return v;
}
Frame frame(int idx, bool cond) {
  Frame f;
  f.cond = cond; f.idx = idx; f.osl = 1.5f * idx; f.iou = .9f; f.eff = .1f * idx;
  f.mem = {{1, 4, 3, 3}, floats(36, 1.f + idx)};
  f.mempos = {{1, 4, 3, 3}, floats(36, 2.f + idx)};
  f.obj_ptr = {{1, 8}, floats(8, 3.f + idx)};
  return f;
}
Obj object(int id, bool active) {
  Obj o;
  o.id = id; o.cond_idx = 5; o.born = 5; o.active = active; o.last_match = 8; o.keep_alive = 3; o.last_area = 77;
  o.max_recent = 2;
  o.cond_frame = frame(5, true);
  o.recent = {frame(6, false), frame(7, false)};
  o.last_low = floats(50, 4.f);
  o.last_high = floats(90, 5.f);
  return o;
}
std::string slurp(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
void spit(const std::string& p, const std::string& s) {
  std::ofstream(p, std::ios::binary | std::ios::trunc).write(s.data(), static_cast<std::streamsize>(s.size()));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: track_checkpoint_validate <scratch dir>\n"); return 2; }
  const std::string a = std::string(argv[1]) + "/a.ckpt", b = std::string(argv[1]) + "/b.ckpt";
  Sam3TrackCheckpoint c;
  c.key = "first=1 last=9"; c.phase = Sam3TrackCheckpoint::Forward; c.next = 8; c.best = 123.25; c.seed = 5;
  c.plateW = 3840; c.plateH = 2160; c.next_id = 3; c.seed_next_id = 2;
  c.rows = {{1001, 0, 1, 2, 3, 4, "masks/1001_00.msk"}, {1002, 2, 5, 6, 7, 8, "masks/1002_02.msk"}};
  c.tracks = {object(0, true), object(1, false), object(2, true)};
  c.seed_tracks = {object(0, true), object(1, true)};
  check(hastur::SaveCheckpoint(a, c), "save");

  Sam3TrackCheckpoint d;
  check(hastur::LoadCheckpoint(a, d), "load");
  check(d.key == c.key && d.phase == c.phase && d.next == 8 && d.best == 123.25 && d.seed == 5 && d.plateW == 3840 &&
            d.plateH == 2160 && d.next_id == 3 && d.seed_next_id == 2, "the run's own fields");
  check(d.rows.size() == 2 && d.rows[1].frame == 1002 && d.rows[1].y1 == 8 && d.rows[1].rel == c.rows[1].rel, "rows");
  check(d.tracks.size() == 3 && d.seed_tracks.size() == 2 && d.tracks[2].id == 2 && d.tracks[2].recent.size() == 2 &&
            d.tracks[2].recent[1].idx == 7 && d.tracks[2].cond_frame.cond, "tracks");
  check(!d.tracks[1].active && d.tracks[1].id == 1 && d.tracks[1].recent.empty(), "a pruned track keeps its place only");
  // Every float, bit for bit (NaN, -0 and denormals included): what comes back is written out the same again.
  check(hastur::SaveCheckpoint(b, d) && slurp(a) == slurp(b) && slurp(a).size() > 1000, "a round trip is exact");

  const std::string whole = slurp(a);
  Sam3TrackCheckpoint e;
  for (size_t n = 0; n < whole.size(); n += 1 + whole.size() / 97) {
    spit(b, whole.substr(0, n));
    check(!hastur::LoadCheckpoint(b, e), "a cut-off file is refused");
    std::string bad = whole;
    bad[n] = static_cast<char>(bad[n] ^ 0x40);
    spit(b, bad);
    check(!hastur::LoadCheckpoint(b, e), "a damaged file is refused");
  }
  check(!hastur::LoadCheckpoint(std::string(argv[1]) + "/none", e) && e.tracks.empty(), "a missing file is refused");
  check(!hastur::SaveCheckpoint(std::string(argv[1]) + "/no/such/dir/x", c), "an unwritable path says so");
  if (!failures) std::printf("track_checkpoint_validate: OK\n");
  return failures ? 1 : 0;
}
