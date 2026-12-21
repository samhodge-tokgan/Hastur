// Copyright the Hastur authors.
// SPDX-License-Identifier: LicenseRef-SAM-License
//
// Sam3TrackCheckpoint — the state of a whole-clip tracking run between two frames, as one file, so a run that
// was stopped can carry on and write exactly what it would have written.
//
// That is possible because the five graphs hold no state: everything a later frame depends on is in the
// driver's ObjStates, in host memory, as the floats the graphs returned. They are stored bit for bit.
//
// The file is written beside its final name and renamed, and carries a length and a digest, so a reader sees a
// whole checkpoint or none. It is a same-machine file: native byte order, no promise across versions.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include "Sam3MultiTracker.h"

namespace hastur {

struct Sam3TrackCheckpoint {
  enum Phase : int32_t { Scan = 0, Forward = 1, Backward = 2 };
  struct Row { long frame = 0; int id = 0; int x0 = 0, y0 = 0, x1 = 0, y1 = 0; std::string rel; };

  std::string key;   // what the run was asked to do; a checkpoint of a different run is not used
  Phase phase = Scan;
  int next = 0;      // the first frame (0-based) of `phase` not yet done
  double best = -1.0;  // scan: the most visible area so far, and (in `seed`) the frame it was on
  int seed = 0;
  int plateW = 0, plateH = 0;
  int next_id = 0, seed_next_id = 0;
  std::vector<Row> rows;
  std::vector<Sam3MultiTracker::ObjState> tracks;
  std::vector<Sam3MultiTracker::ObjState> seed_tracks;  // forward pass only: where the backward pass starts
};

namespace ckpt {

constexpr char kMagic[8] = {'H', 'T', 'C', 'K', 'P', 'T', '0', '1'};

// FNV-1a over 8-byte words: for a torn or damaged file, at a small fraction of the time the write takes.
inline void Digest(uint64_t& h, const void* data, size_t n) {
  const char* p = static_cast<const char*>(data);
  for (; n >= 8; p += 8, n -= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * 1099511628211ull;
    h ^= h >> 32;
  }
  for (; n; ++p, --n) h = (h ^ static_cast<unsigned char>(*p)) * 1099511628211ull;
}

// Writer and Reader go straight to and from the file: the state can be hundreds of megabytes, and this runs
// beside a tracker that is already using most of a small machine. They share one list of fields (each Fields()
// below), so the two directions cannot drift apart.
struct Writer {
  FILE* f;
  bool ok = true;
  uint64_t size = 0, digest = 1469598103934665603ull;
  void raw(const void* p, size_t n) {
    if (!ok || n == 0) return;
    ok = std::fwrite(p, 1, n, f) == n;
    size += n;
    Digest(digest, p, n);
  }
  template <class T> void pod(const T& v) { raw(&v, sizeof(T)); }
  template <class T> void array(const std::vector<T>& v) { pod<uint64_t>(v.size()); raw(v.data(), v.size() * sizeof(T)); }
  void text(const std::string& s) { pod<uint64_t>(s.size()); raw(s.data(), s.size()); }
  template <class List, class F> void each(const List& list, F&& item) {
    pod<uint64_t>(list.size());
    for (const auto& i : list) item(i);
  }
};

struct Reader {
  FILE* f;
  uint64_t left;  // of the size the header gives: no count can ask for more than the file holds
  bool ok = true;
  uint64_t digest = 1469598103934665603ull;
  void raw(void* p, size_t n) {
    if (!ok || n == 0) return;
    ok = n <= left && std::fread(p, 1, n, f) == n;
    if (!ok) return;
    left -= n;
    Digest(digest, p, n);
  }
  template <class T> void pod(T& v) { raw(&v, sizeof(T)); }
  uint64_t count(size_t item) {
    uint64_t n = 0;
    pod(n);
    if (n > left / item) ok = false;
    return ok ? n : 0;
  }
  template <class T> void array(std::vector<T>& v) { v.resize(count(sizeof(T))); raw(v.data(), v.size() * sizeof(T)); }
  void text(std::string& s) { s.resize(count(1)); raw(&s[0], s.size()); }
  template <class List, class F> void each(List& list, F&& item) {
    list.clear();
    for (uint64_t n = count(1); ok && n; --n) { list.emplace_back(); item(list.back()); }
  }
};

template <class IO, class S> void Fields(IO& io, S& f, const Sam3MultiTracker::Frame*) {
  io.pod(f.cond); io.pod(f.idx); io.pod(f.osl); io.pod(f.iou); io.pod(f.eff);
  for (auto* t : {&f.mem, &f.mempos, &f.obj_ptr}) { io.array(t->shape); io.array(t->data); }
}

template <class IO, class S> void Fields(IO& io, S& o, const Sam3MultiTracker::ObjState*) {
  io.pod(o.id); io.pod(o.cond_idx); io.pod(o.born); io.pod(o.active); io.pod(o.last_match);
  io.pod(o.keep_alive); io.pod(o.last_area); io.pod(o.max_recent);
  // A pruned track is never propagated, matched or recorded again: only its place in the list is kept.
  if (!o.active) return;
  Fields(io, o.cond_frame, static_cast<const Sam3MultiTracker::Frame*>(nullptr));
  io.each(o.recent, [&](auto& f) { Fields(io, f, static_cast<const Sam3MultiTracker::Frame*>(nullptr)); });
  io.array(o.last_low);
  io.array(o.last_high);
}

template <class IO, class S> void Fields(IO& io, S& c, const Sam3TrackCheckpoint*) {
  io.text(c.key);
  io.pod(c.phase); io.pod(c.next); io.pod(c.best); io.pod(c.seed); io.pod(c.plateW); io.pod(c.plateH);
  io.pod(c.next_id); io.pod(c.seed_next_id);
  io.each(c.rows, [&](auto& r) {
    io.pod(r.frame); io.pod(r.id); io.pod(r.x0); io.pod(r.y0); io.pod(r.x1); io.pod(r.y1); io.text(r.rel);
  });
  for (auto* list : {&c.tracks, &c.seed_tracks})
    io.each(*list, [&](auto& o) { Fields(io, o, static_cast<const Sam3MultiTracker::ObjState*>(nullptr)); });
}

}  // namespace ckpt

// False if the file could not be written; the previous checkpoint, if any, is then still there.
inline bool SaveCheckpoint(const std::string& path, const Sam3TrackCheckpoint& c) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  uint64_t head[2] = {0, 0};  // size and digest, filled in at the end
  ckpt::Writer w{f};
  w.ok = std::fwrite(ckpt::kMagic, 1, 8, f) == 8 && std::fwrite(head, 1, sizeof(head), f) == sizeof(head);
  ckpt::Fields(w, c, static_cast<const Sam3TrackCheckpoint*>(nullptr));
  head[0] = w.size;
  head[1] = w.digest;
  bool ok = w.ok && std::fseek(f, 8, SEEK_SET) == 0 && std::fwrite(head, 1, sizeof(head), f) == sizeof(head) &&
            std::fflush(f) == 0;
  // Without this the rename can reach the disk before the bytes do.
#if defined(_WIN32)
  ok = ok && _commit(_fileno(f)) == 0;
#else
  ok = ok && ::fsync(::fileno(f)) == 0;
#endif
  ok = std::fclose(f) == 0 && ok;
  std::error_code ec;
  if (ok) std::filesystem::rename(tmp, path, ec);
  if (ok && !ec) return true;
  std::filesystem::remove(tmp, ec);
  return false;
}

// False when there is no whole checkpoint at `path`; `c` is then unchanged.
inline bool LoadCheckpoint(const std::string& path, Sam3TrackCheckpoint& c) {
  std::error_code ec;
  const uint64_t size = std::filesystem::file_size(path, ec);
  if (ec) return false;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  char magic[8];
  uint64_t head[2];
  bool ok = std::fread(magic, 1, 8, f) == 8 && !std::memcmp(magic, ckpt::kMagic, 8) &&
            std::fread(head, 1, sizeof(head), f) == sizeof(head) && head[0] + 8 + sizeof(head) == size;
  Sam3TrackCheckpoint got;
  if (ok) {
    ckpt::Reader r{f, head[0]};
    ckpt::Fields(r, got, static_cast<const Sam3TrackCheckpoint*>(nullptr));
    ok = r.ok && r.left == 0 && r.digest == head[1];
  }
  std::fclose(f);
  if (ok) c = std::move(got);
  return ok;
}

}  // namespace hastur
