// Checks that a controller library implements moravec.controller/v1 the way the
// station expects: every required function, the recommended mv_last_error and
// mv_abi_version (with the right version), and optional debug output as a pair
// with names the station accepts.
//
//   abi_check <path/to/libcontroller.so>

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <set>
#include <string>

#include "moravec_controller.h"

namespace {

int failures = 0;

void fail(const char *format, const char *detail = "") {
  std::fprintf(stderr, format, detail);
  std::fputc('\n', stderr);
  ++failures;
}

// Lowercase words of [a-z0-9_] starting with a letter, optionally joined with
// dots ("ik.position_error"), at most MV_DEBUG_NAME_MAX - 1 characters.
bool valid_debug_name(const char *name) {
  const size_t length = std::strlen(name);
  if (length == 0 || length > MV_DEBUG_NAME_MAX - 1) return false;
  bool word_start = true;
  for (size_t i = 0; i < length; ++i) {
    const char ch = name[i];
    if (ch == '.') {
      if (word_start) return false;  // empty word
      word_start = true;
      continue;
    }
    const bool letter = ch >= 'a' && ch <= 'z';
    const bool digit_or_underscore = (ch >= '0' && ch <= '9') || ch == '_';
    if (word_start && !letter) return false;
    if (!letter && !digit_or_underscore) return false;
    word_start = false;
  }
  return !word_start;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: abi_check <controller.so>\n");
    return 2;
  }
  void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  for (const char *name : {"mv_configure", "mv_activate", "mv_update", "mv_deactivate", "mv_cleanup",
                           "mv_last_error", "mv_abi_version"}) {
    if (dlsym(library, name) == nullptr) fail("missing symbol %s", name);
  }
  if (auto version = reinterpret_cast<decltype(&mv_abi_version)>(dlsym(library, "mv_abi_version"))) {
    if (version() != MV_ABI_VERSION) fail("mv_abi_version() does not return MV_ABI_VERSION");
  }

  auto names = reinterpret_cast<decltype(&mv_debug_names)>(dlsym(library, "mv_debug_names"));
  auto values = reinterpret_cast<decltype(&mv_debug_values)>(dlsym(library, "mv_debug_values"));
  if ((names == nullptr) != (values == nullptr)) fail("export both mv_debug_names and mv_debug_values, or neither");
  if (names != nullptr) {
    // Debug names are read after a successful mv_configure; configure with a
    // minimal one-joint spec and empty params.
    auto configure = reinterpret_cast<decltype(&mv_configure)>(dlsym(library, "mv_configure"));
    auto cleanup = reinterpret_cast<decltype(&mv_cleanup)>(dlsym(library, "mv_cleanup"));
    const char *arm[] = {"arm"};
    const char *joint[] = {"joint1"};
    const uint32_t joint_arm[] = {0};
    const double low[] = {-1}, high[] = {1}, velocity[] = {1}, effort[] = {1};
    const mv_spec spec{MV_ABI_VERSION, "test", 1, arm, 1, joint, joint_arm, low, high,
                       velocity, effort, 1, 1000.0, MV_COMMAND_JOINT_POSITION};
    void *ctx = nullptr;
    if (configure != nullptr && configure(&spec, "{}", &ctx) == MV_OK) {
      const char *list[MV_DEBUG_MAX_VALUES] = {};
      const uint32_t count = names(ctx, list, MV_DEBUG_MAX_VALUES);
      if (count > MV_DEBUG_MAX_VALUES) fail("mv_debug_names returned more than MV_DEBUG_MAX_VALUES");
      std::set<std::string> seen;
      for (uint32_t i = 0; i < count && i < MV_DEBUG_MAX_VALUES; ++i) {
        if (list[i] == nullptr) {
          fail("debug name is null");
          continue;
        }
        if (!valid_debug_name(list[i])) fail("invalid debug name '%s'", list[i]);
        if (!seen.insert(list[i]).second) fail("duplicate debug name '%s'", list[i]);
      }
    } else {
      std::fprintf(stderr, "note: mv_configure refused the minimal spec; debug names not checked\n");
    }
    if (cleanup != nullptr) cleanup(ctx);
  }
  dlclose(library);
  std::printf("%s: %s\n", argv[1], failures == 0 ? "conforms to moravec.controller/v1" : "does not conform");
  return failures == 0 ? 0 : 1;
}
