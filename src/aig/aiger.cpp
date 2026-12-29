#include "aig/aiger.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <system_error>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "aig/canon.hpp"

namespace aig {

namespace {

using u64 = std::uint64_t;

// Counts in the header are rejected above this value before any arithmetic,
// so the small sums and products below cannot overflow 64 bits.
constexpr u64 kHeaderNumberMax = u64{1} << 62;

Error format_error(std::string message) {
  return Error{ErrorCode::kFormat, std::move(message)};
}
Error limit_error(std::string message) {
  return Error{ErrorCode::kLimit, std::move(message)};
}

// Byte reader over memory or, with a stream, over a fixed-size window that
// is refilled as the parser advances. Offsets in messages are file offsets.
class Cursor {
 public:
  explicit Cursor(std::string_view data) : data_(data), total_(data.size()) {}
  Cursor(std::istream& in, std::size_t total)
      : total_(total), in_(&in), buf_(kWindow) {}

  std::size_t remaining() const { return total_ - offset(); }

  bool consume(char c) {
    if (!ensure(1) || data_[pos_] != c) return false;
    ++pos_;
    return true;
  }
  bool consume(std::string_view s) {
    if (!ensure(s.size()) || !data_.substr(pos_).starts_with(s)) return false;
    pos_ += s.size();
    return true;
  }
  std::optional<unsigned char> next_byte() {
    if (pos_ >= data_.size() && !ensure(1)) return std::nullopt;
    return static_cast<unsigned char>(data_[pos_++]);
  }

  // Decodes one 7-bit varint of at most 5 bytes (32 bits) when 5 bytes are in
  // the window; returns false (nothing consumed) otherwise or when malformed.
  bool fast_varint(u64& value) {
    if (data_.size() - pos_ < 5 && !ensure(5)) return false;
    const auto* p = reinterpret_cast<const unsigned char*>(data_.data() + pos_);
    u64 v = p[0] & 0x7fu;
    std::size_t n = 1;
    while (p[n - 1] & 0x80u) {
      if (n == 5) return false;
      v |= u64{p[n] & 0x7fu} << (7 * n);
      ++n;
    }
    if (v > 0xffffffffu) return false;
    pos_ += n;
    value = v;
    return true;
  }

  // Decimal number without sign; at least one digit.
  Result<u64> number(std::string_view what) {
    const std::size_t start = offset();
    u64 value = 0;
    bool any = false;
    while (ensure(1) && data_[pos_] >= '0' && data_[pos_] <= '9') {
      const u64 digit = static_cast<u64>(data_[pos_] - '0');
      if (value > (kHeaderNumberMax - digit) / 10) {
        return std::unexpected(
            limit_error(std::format("{} at byte {} is too large", what, start)));
      }
      value = value * 10 + digit;
      ++pos_;
      any = true;
    }
    if (!any) {
      return std::unexpected(
          format_error(std::format("expected {} at byte {}", what, start)));
    }
    return value;
  }

  Result<void> expect(char c, std::string_view what) {
    if (consume(c)) return {};
    return std::unexpected(
        format_error(std::format("expected {} at byte {}", what, offset())));
  }

 private:
  static constexpr std::size_t kWindow = std::size_t{1} << 20;

  std::size_t offset() const { return base_ + pos_; }

  // Makes at least n bytes available at pos_ when the input has them.
  bool ensure(std::size_t n) {
    if (data_.size() - pos_ >= n) return true;
    if (!in_) return false;
    const std::size_t keep = data_.size() - pos_;
    std::memmove(buf_.data(), buf_.data() + pos_, keep);
    base_ += pos_;
    pos_ = 0;
    in_->read(buf_.data() + keep, static_cast<std::streamsize>(buf_.size() - keep));
    data_ = std::string_view(buf_.data(), keep + static_cast<std::size_t>(in_->gcount()));
    return data_.size() >= n;
  }

  std::string_view data_;
  std::size_t pos_ = 0;
  std::size_t base_ = 0;
  std::size_t total_ = 0;
  std::istream* in_ = nullptr;
  std::vector<char> buf_;
};

struct Header {
  bool binary = false;
  u64 m = 0, i = 0, l = 0, o = 0, a = 0;
  std::array<u64, 4> bcjf{};  // absent fields read as 0
};

Result<Header> parse_header(Cursor& cur) {
  Header h;
  if (cur.consume("aig ")) {
    h.binary = true;
  } else if (!cur.consume("aag ")) {
    return std::unexpected(format_error("missing 'aig' or 'aag' header"));
  }
  std::array<u64*, 5> fields{&h.m, &h.i, &h.l, &h.o, &h.a};
  constexpr std::array<std::string_view, 5> names{"M", "I", "L", "O", "A"};
  for (std::size_t k = 0; k < fields.size(); ++k) {
    if (k > 0) {
      if (auto ok = cur.expect(' ', "a space in the header"); !ok) {
        return std::unexpected(ok.error());
      }
    }
    auto v = cur.number(names[k]);
    if (!v) return std::unexpected(v.error());
    *fields[k] = *v;
  }
  constexpr std::array<std::string_view, 4> extra{"B", "C", "J", "F"};
  for (std::size_t k = 0; k < extra.size() && cur.consume(' '); ++k) {
    auto v = cur.number(extra[k]);
    if (!v) return std::unexpected(v.error());
    h.bcjf[k] = *v;
  }
  if (auto ok = cur.expect('\n', "end of header line"); !ok) {
    return std::unexpected(ok.error());
  }
  if (h.l != 0) {
    return std::unexpected(Error{ErrorCode::kUnsupported,
                                 "latches are not supported (L must be 0)"});
  }
  for (std::size_t k = 0; k < extra.size(); ++k) {
    if (h.bcjf[k] != 0) {
      return std::unexpected(
          Error{ErrorCode::kUnsupported,
                std::format("AIGER 1.9 field {} must be 0", extra[k])});
    }
  }
  return h;
}

Result<void> check_limits(const Header& h, const Cursor& cur,
                          const ReadOptions& options) {
  if (h.m >= kMaxNodeId) {
    return std::unexpected(limit_error("maximum variable index M too large"));
  }
  const u64 nodes = 1 + h.i + h.a;
  if (nodes > options.max_nodes || nodes > kMaxNodeId) {
    return std::unexpected(limit_error(std::format(
        "{} nodes exceed the limit of {}", nodes,
        std::min<u64>(options.max_nodes, kMaxNodeId))));
  }
  // Every record needs at least this many bytes, so a short file cannot make
  // us allocate memory for counts it does not contain.
  const u64 min_bytes = h.binary
                             ? 2 * h.o + 2 * h.a
                             : 2 * h.i + 2 * h.o + 6 * h.a;
  if (min_bytes > cur.remaining()) {
    return std::unexpected(
        format_error("file is shorter than the counts in its header"));
  }
  if (h.binary && h.m != h.i + h.l + h.a) {
    return std::unexpected(format_error("binary header requires M = I + L + A"));
  }
  if (!h.binary && h.i + h.a > h.m) {
    return std::unexpected(format_error("I + A exceeds M"));
  }
  return {};
}

Result<Lit> literal_line(Cursor& cur, u64 max_lit, std::string_view what) {
  auto v = cur.number(what);
  if (!v) return std::unexpected(v.error());
  if (*v > max_lit) {
    return std::unexpected(format_error(
        std::format("{} literal {} exceeds 2M+1 = {}", what, *v, max_lit)));
  }
  if (auto ok = cur.expect('\n', "end of line"); !ok) {
    return std::unexpected(ok.error());
  }
  return static_cast<Lit>(*v);
}

Result<u64> read_varint(Cursor& cur) {
  u64 value = 0;
  if (cur.fast_varint(value)) return value;
  for (unsigned shift = 0;; shift += 7) {
    auto byte = cur.next_byte();
    if (!byte) {
      return std::unexpected(format_error("binary AND section is truncated"));
    }
    value |= u64{static_cast<unsigned>(*byte & 0x7fu)} << shift;
    if ((*byte & 0x80u) == 0) break;
    if (shift >= 28) {
      return std::unexpected(format_error("binary delta does not fit 32 bits"));
    }
  }
  if (value > 0xffffffffu) {
    return std::unexpected(format_error("binary delta does not fit 32 bits"));
  }
  return value;
}

Result<Aig> parse_binary(Cursor& cur, const Header& h) {
  const u64 max_lit = 2 * h.m + 1;
  Aig g = Aig::with_inputs(static_cast<std::uint32_t>(h.i));
  g.pos.reserve(h.o);
  for (u64 k = 0; k < h.o; ++k) {
    auto lit = literal_line(cur, max_lit, "output");
    if (!lit) return std::unexpected(lit.error());
    g.pos.push_back(*lit);
  }
  g.fanin0.reserve(1 + h.i + h.a);
  g.fanin1.reserve(1 + h.i + h.a);
  for (u64 k = 0; k < h.a; ++k) {
    const u64 lhs = 2 * (h.i + 1 + k);
    auto d0 = read_varint(cur);
    if (!d0) return std::unexpected(d0.error());
    auto d1 = read_varint(cur);
    if (!d1) return std::unexpected(d1.error());
    if (*d0 == 0 || *d0 > lhs) {
      return std::unexpected(format_error(
          std::format("AND {} has an invalid first delta {}", lhs, *d0)));
    }
    const u64 rhs0 = lhs - *d0;
    if (*d1 > rhs0) {
      return std::unexpected(format_error(
          std::format("AND {} has an invalid second delta {}", lhs, *d1)));
    }
    const u64 rhs1 = rhs0 - *d1;
    // Smaller literal first, so a canonical file parses back unchanged.
    g.add_and(static_cast<Lit>(rhs1), static_cast<Lit>(rhs0));
  }
  return g;
}

// Reads the binary AND section straight into the canonicalizer: same result
// as parse_binary() followed by canonicalize(), without the raw graph.
Result<Aig> read_binary_canonical(Cursor& cur, const Header& h) {
  const u64 max_lit = 2 * h.m + 1;
  std::vector<Lit> pos;
  pos.reserve(h.o);
  for (u64 k = 0; k < h.o; ++k) {
    auto lit = literal_line(cur, max_lit, "output");
    if (!lit) return std::unexpected(lit.error());
    pos.push_back(*lit);
  }
  Canonicalizer canon;
  canon.keep_old_to_new(false);
  canon.begin_stream(static_cast<std::uint32_t>(h.i), static_cast<std::uint32_t>(h.a));
  // Decode a block of deltas, then hash it: the two phases keep their own
  // working sets (the file window vs. the node map and hash table).
  constexpr std::size_t kBlock = 4096;
  std::array<std::array<Lit, 2>, kBlock> block;
  for (u64 k = 0; k < h.a;) {
    const std::size_t count = static_cast<std::size_t>(std::min<u64>(kBlock, h.a - k));
    for (std::size_t j = 0; j < count; ++j, ++k) {
      const u64 lhs = 2 * (h.i + 1 + k);
      auto d0 = read_varint(cur);
      if (!d0) return std::unexpected(d0.error());
      auto d1 = read_varint(cur);
      if (!d1) return std::unexpected(d1.error());
      if (*d0 == 0 || *d0 > lhs) {
        return std::unexpected(format_error(
            std::format("AND {} has an invalid first delta {}", lhs, *d0)));
      }
      const u64 rhs0 = lhs - *d0;
      if (*d1 > rhs0) {
        return std::unexpected(format_error(
            std::format("AND {} has an invalid second delta {}", lhs, *d1)));
      }
      block[j] = {static_cast<Lit>(rhs0 - *d1), static_cast<Lit>(rhs0)};
    }
    for (std::size_t j = 0; j < count; ++j) canon.stream_and(block[j][0], block[j][1]);
  }
  return canon.finish_stream(static_cast<std::uint32_t>(h.i), pos);
}

Result<Aig> parse_ascii(Cursor& cur, const Header& h) {
  const u64 max_lit = 2 * h.m + 1;
  const auto ni = static_cast<std::uint32_t>(h.i);
  const auto na = static_cast<std::uint32_t>(h.a);

  std::vector<Lit> inputs(ni);
  for (std::uint32_t k = 0; k < ni; ++k) {
    auto lit = literal_line(cur, max_lit, "input");
    if (!lit) return std::unexpected(lit.error());
    if (lit_is_complement(*lit) || lit_id(*lit) == 0) {
      return std::unexpected(
          format_error(std::format("input literal {} is invalid", *lit)));
    }
    inputs[k] = *lit;
  }
  std::vector<Lit> outputs(h.o);
  for (u64 k = 0; k < h.o; ++k) {
    auto lit = literal_line(cur, max_lit, "output");
    if (!lit) return std::unexpected(lit.error());
    outputs[k] = *lit;
  }
  std::vector<std::array<Lit, 3>> ands(na);  // lhs, rhs0, rhs1
  for (std::uint32_t k = 0; k < na; ++k) {
    for (int f = 0; f < 3; ++f) {
      if (f > 0) {
        if (auto ok = cur.expect(' ', "a space in an AND line"); !ok) {
          return std::unexpected(ok.error());
        }
      }
      auto v = cur.number("AND literal");
      if (!v) return std::unexpected(v.error());
      if (*v > max_lit) {
        return std::unexpected(format_error(
            std::format("AND literal {} exceeds 2M+1 = {}", *v, max_lit)));
      }
      ands[k][f] = static_cast<Lit>(*v);
    }
    if (auto ok = cur.expect('\n', "end of AND line"); !ok) {
      return std::unexpected(ok.error());
    }
    if (lit_is_complement(ands[k][0]) || lit_id(ands[k][0]) == 0) {
      return std::unexpected(format_error(
          std::format("AND left-hand side {} is invalid", ands[k][0])));
    }
  }
  // Symbols and comments that follow are ignored.

  // Slots: inputs are 0..I-1, ANDs are I..I+A-1. Map file variables to slots
  // with a sorted table so memory stays proportional to the file size.
  constexpr std::uint32_t kConstSlot = 0xffffffffu;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> defs;
  defs.reserve(std::size_t{ni} + na);
  for (std::uint32_t k = 0; k < ni; ++k) defs.emplace_back(lit_id(inputs[k]), k);
  for (std::uint32_t k = 0; k < na; ++k) {
    defs.emplace_back(lit_id(ands[k][0]), ni + k);
  }
  std::ranges::sort(defs);
  for (std::size_t k = 1; k < defs.size(); ++k) {
    if (defs[k].first == defs[k - 1].first) {
      return std::unexpected(format_error(
          std::format("variable {} is defined twice", defs[k].first)));
    }
  }
  auto slot_of = [&](Lit lit) -> Result<std::uint32_t> {
    const NodeId var = lit_id(lit);
    if (var == 0) return kConstSlot;
    auto it = std::ranges::lower_bound(defs, var, {},
                                       &std::pair<std::uint32_t, std::uint32_t>::first);
    if (it == defs.end() || it->first != var) {
      return std::unexpected(
          format_error(std::format("variable {} is used but not defined", var)));
    }
    return it->second;
  };

  // Fanin slots of every AND (kConstSlot for the constant).
  std::vector<std::array<std::uint32_t, 2>> fanin_slot(na);
  bool line_topological = true;
  for (std::uint32_t k = 0; k < na; ++k) {
    for (int f = 0; f < 2; ++f) {
      auto s = slot_of(ands[k][1 + f]);
      if (!s) return std::unexpected(s.error());
      fanin_slot[k][f] = *s;
      if (*s != kConstSlot && *s >= ni && *s - ni >= k) line_topological = false;
    }
  }
  for (Lit lit : outputs) {
    if (auto s = slot_of(lit); !s) return std::unexpected(s.error());
  }

  // Order of AND lines in the result.
  std::vector<std::uint32_t> order;
  order.reserve(na);
  if (line_topological) {
    for (std::uint32_t k = 0; k < na; ++k) order.push_back(k);
  } else {
    // Kahn's algorithm; ready ANDs leave in order of their file variable.
    std::vector<std::uint32_t> pending(na, 0);
    std::vector<std::uint32_t> fanout_start(std::size_t{na} + 1, 0);
    for (std::uint32_t k = 0; k < na; ++k) {
      for (std::uint32_t s : fanin_slot[k]) {
        if (s != kConstSlot && s >= ni) {
          ++pending[k];
          ++fanout_start[s - ni + 1];
        }
      }
    }
    for (std::uint32_t k = 0; k < na; ++k) fanout_start[k + 1] += fanout_start[k];
    std::vector<std::uint32_t> fanouts(fanout_start[na]);
    std::vector<std::uint32_t> fill(fanout_start.begin(), fanout_start.end() - 1);
    for (std::uint32_t k = 0; k < na; ++k) {
      for (std::uint32_t s : fanin_slot[k]) {
        if (s != kConstSlot && s >= ni) fanouts[fill[s - ni]++] = k;
      }
    }
    using Item = std::pair<NodeId, std::uint32_t>;  // file variable, AND index
    std::priority_queue<Item, std::vector<Item>, std::greater<>> ready;
    for (std::uint32_t k = 0; k < na; ++k) {
      if (pending[k] == 0) ready.emplace(lit_id(ands[k][0]), k);
    }
    while (!ready.empty()) {
      const std::uint32_t k = ready.top().second;
      ready.pop();
      order.push_back(k);
      for (std::uint32_t e = fanout_start[k]; e < fanout_start[k + 1]; ++e) {
        const std::uint32_t f = fanouts[e];
        if (--pending[f] == 0) ready.emplace(lit_id(ands[f][0]), f);
      }
    }
    if (order.size() != na) {
      return std::unexpected(format_error("AND definitions form a cycle"));
    }
  }

  // Slot -> node ID in the result.
  std::vector<NodeId> node_of(std::size_t{ni} + na);
  for (std::uint32_t k = 0; k < ni; ++k) node_of[k] = k + 1;
  for (std::uint32_t pos = 0; pos < na; ++pos) node_of[ni + order[pos]] = ni + 1 + pos;
  auto map_lit = [&](Lit lit) -> Lit {
    const NodeId var = lit_id(lit);
    if (var == 0) return lit;
    auto it = std::ranges::lower_bound(defs, var, {},
                                       &std::pair<std::uint32_t, std::uint32_t>::first);
    return make_lit(node_of[it->second], lit_is_complement(lit));
  };

  Aig g = Aig::with_inputs(ni);
  g.fanin0.reserve(std::size_t{ni} + 1 + na);
  g.fanin1.reserve(std::size_t{ni} + 1 + na);
  for (std::uint32_t k : order) g.add_and(map_lit(ands[k][1]), map_lit(ands[k][2]));
  g.pos.reserve(outputs.size());
  for (Lit lit : outputs) g.add_po(map_lit(lit));
  return g;
}

void put_varint(std::string& out, std::uint32_t x) {
  while (x & ~0x7fu) {
    out.push_back(static_cast<char>((x & 0x7fu) | 0x80u));
    x >>= 7;
  }
  out.push_back(static_cast<char>(x));
}

}  // namespace

Result<Aig> parse_aiger(std::string_view data, const ReadOptions& options) {
  Cursor cur(data);
  auto header = parse_header(cur);
  if (!header) return std::unexpected(header.error());
  if (auto ok = check_limits(*header, cur, options); !ok) {
    return std::unexpected(ok.error());
  }
  return header->binary ? parse_binary(cur, *header) : parse_ascii(cur, *header);
}

Result<Aig> read_aiger(std::string_view data, const ReadOptions& options) {
  Cursor cur(data);
  auto header = parse_header(cur);
  if (!header) return std::unexpected(header.error());
  if (auto ok = check_limits(*header, cur, options); !ok) {
    return std::unexpected(ok.error());
  }
  if (header->binary) return read_binary_canonical(cur, *header);
  auto raw = parse_ascii(cur, *header);
  if (!raw) return raw;
  return canonicalize(std::move(*raw));
}

namespace {

enum class Canonicalize { kNo, kYes };

// Reads a file into a graph: raw (parse_aiger) or canonical (read_aiger).
Result<Aig> read_file(const std::filesystem::path& path, const ReadOptions& options,
                      Canonicalize mode) {
  const bool canonical = mode == Canonicalize::kYes;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::unexpected(
        Error{ErrorCode::kIo, std::format("cannot open '{}'", path.string())});
  }
  auto io_error = [&] {
    return std::unexpected(
        Error{ErrorCode::kIo, std::format("cannot read '{}'", path.string())});
  };
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0) return io_error();
  in.seekg(0, std::ios::beg);
  // Binary files stream through a small window; ASCII needs the whole text
  // for its definition table and is read in one piece.
  Cursor cur(in, static_cast<std::size_t>(size));
  auto header = parse_header(cur);
  if (!header) {
    if (!in.bad()) return std::unexpected(header.error());
    return io_error();
  }
  if (auto ok = check_limits(*header, cur, options); !ok) {
    return std::unexpected(ok.error());
  }
  if (header->binary) {
    auto g = canonical ? read_binary_canonical(cur, *header) : parse_binary(cur, *header);
    if (!g && in.bad()) return io_error();
    return g;
  }
  in.clear();
  in.seekg(0, std::ios::beg);
  std::string data(static_cast<std::size_t>(size), '\0');
  if (!in.read(data.data(), size)) return io_error();
  auto raw = parse_aiger(data, options);
  std::string().swap(data);
  if (!raw || !canonical) return raw;
  return canonicalize(std::move(*raw));
}

}  // namespace

Result<Aig> read_aiger_file(const std::filesystem::path& path,
                            const ReadOptions& options) {
  return read_file(path, options, Canonicalize::kYes);
}

Result<Aig> parse_aiger_file(const std::filesystem::path& path,
                             const ReadOptions& options) {
  return read_file(path, options, Canonicalize::kNo);
}

Result<std::string> write_aiger(const Aig& g) {
  if (auto ok = check_topological(g); !ok) return std::unexpected(ok.error());
  std::string out = std::format("aig {} {} 0 {} {}\n", g.num_nodes() - 1,
                                g.num_pis, g.num_pos(), g.num_ands());
  for (Lit po : g.pos) {
    out += std::to_string(po);
    out.push_back('\n');
  }
  for (NodeId id = g.first_and(); id < g.num_nodes(); ++id) {
    const Lit lhs = make_lit(id);
    const Lit hi = std::max(g.fanin0[id], g.fanin1[id]);
    const Lit lo = std::min(g.fanin0[id], g.fanin1[id]);
    put_varint(out, lhs - hi);
    put_varint(out, hi - lo);
  }
  return out;
}

Result<void> write_aiger_file(const Aig& g, const std::filesystem::path& path) {
  auto bytes = write_aiger(g);
  if (!bytes) return std::unexpected(bytes.error());
  return write_file_bytes(path, *bytes);
}

Result<void> write_file_bytes(const std::filesystem::path& path, std::string_view bytes) {
  namespace fs = std::filesystem;
  const auto io_error = [&](const char* what, int error) {
    return std::unexpected(Error{ErrorCode::kIo, std::format("cannot {} '{}': {}", what,
                                                             path.string(), std::generic_category().message(error))});
  };
  // Writes everything and closes `fd`; returns 0 or the first errno.
  const auto put = [&](int fd, mode_t mode, bool set_mode) -> int {
    const char* data = bytes.data();
    std::size_t left = bytes.size();
    int error = 0;
    while (left > 0 && error == 0) {
      const auto n = ::write(fd, data, left);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        error = n < 0 ? errno : EIO;
      } else {
        data += n;
        left -= static_cast<std::size_t>(n);
      }
    }
    if (error == 0 && set_mode && ::fchmod(fd, mode) != 0) error = errno;
    if (::close(fd) != 0 && error == 0) error = errno;
    return error;
  };

  // What the path names, following symlinks the way open() does (so /dev/stdout is the pipe).
  std::error_code ec;
  const auto status = fs::status(path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) return io_error("stat", ec.value());
  // A device or pipe is written in place.
  if (fs::exists(status) && !fs::is_regular_file(status)) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC);
    if (fd < 0) return io_error("open", errno);
    if (const int error = put(fd, 0, false)) return io_error("write", error);
    return {};
  }
  // A file is written beside its destination and renamed over it, so a failed write leaves the
  // previous file whole. The destination is the file behind any symlinks, even a dangling one.
  auto target = path;
  if (fs::exists(status)) {
    target = fs::canonical(path, ec);
    if (ec) return io_error("resolve", ec.value());
  } else {
    for (int hops = 0;; ++hops) {
      // A missing name ends the chain (a new file); any other error is reported.
      const auto link_status = fs::symlink_status(target, ec);
      if (ec && ec != std::errc::no_such_file_or_directory) return io_error("resolve", ec.value());
      if (!fs::is_symlink(link_status)) break;
      if (hops == 40) return io_error("resolve", ELOOP);
      auto link = fs::read_symlink(target, ec);
      if (ec) return io_error("resolve", ec.value());
      target = link.is_absolute() ? link : target.parent_path() / link;
    }
  }
  // The temporary file is created exclusively and owner-only, and takes its final mode just
  // before the rename: the replaced file's, or what a new file gets under the umask.
  const bool replace = fs::exists(status);
  static std::atomic<unsigned> serial{0};
  std::random_device random;
  std::string temp;
  int fd = -1;
  for (int attempt = 0; fd < 0 && attempt < 100; ++attempt) {
    auto name = target;
    // Short, so any destination name fits: the pid, a serial and a random word keep it unique.
    name.replace_filename(std::format(".aig-{}-{}-{:08x}.tmp", static_cast<long>(::getpid()),
                                      serial++, random()));
    temp = name.string();
    fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0 && errno != EEXIST) return io_error("open", errno);
  }
  if (fd < 0) {
    return std::unexpected(Error{ErrorCode::kIo,
                                 std::format("cannot create a temporary file beside '{}'",
                                             path.string())});
  }
  auto mode = static_cast<mode_t>(status.permissions() & fs::perms::mask);
  if (!replace) {
    // The umask, read without changing it (umask() would, for every thread); 022 if unknown.
    mode_t mask = 022;
    std::ifstream status_file("/proc/self/status");
    for (std::string line; std::getline(status_file, line);) {
      if (line.starts_with("Umask:")) {
        const auto digits = line.find_first_not_of(" \t", 6);
        unsigned value = 0;
        if (digits != std::string::npos &&
            std::from_chars(line.data() + digits, line.data() + line.size(), value, 8).ec ==
                std::errc{})
          mask = static_cast<mode_t>(value);
        break;
      }
    }
    mode = 0666 & ~mask;
  }
  int error = put(fd, mode, true);
  if (error == 0 && ::rename(temp.c_str(), target.c_str()) != 0) error = errno;
  if (error != 0) {
    ::unlink(temp.c_str());
    return io_error("write", error);
  }
  return {};
}

}  // namespace aig
