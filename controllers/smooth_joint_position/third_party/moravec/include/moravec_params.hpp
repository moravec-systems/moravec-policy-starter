// moravec_params.hpp: read the params YAML passed to mv_configure.
//
// Header-only C++17 helper for controller authors. The station passes the
// manifest's `params` object as YAML; this parser accepts the subset that
// objects produce: block mappings and sequences (any indentation, including
// PyYAML's "- item" at the key's indentation), flow collections ([1, 2],
// {a: 1}), JSON, plain/quoted scalars, numbers, booleans, null and # comments.
// Anchors, tags, multi-line scalars and multiple documents are not supported
// and raise ParamsError. Call only from mv_configure: it allocates.
//
//   moravec::Params params = moravec::Params::parse(params_yaml);
//   std::vector<double> kp = params.numbers("stiffness", 7, {400, 400, ...});
//   double damping = params.number("damping_ratio", 1.0);

#pragma once

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moravec {

class ParamsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Value {
 public:
  enum class Kind { Null, Bool, Number, String, List, Map };

  Value() = default;
  static Value boolean(bool b) { Value v; v.kind_ = Kind::Bool; v.bool_ = b; return v; }
  static Value number(double d) { Value v; v.kind_ = Kind::Number; v.number_ = d; return v; }
  static Value string(std::string s) { Value v; v.kind_ = Kind::String; v.string_ = std::move(s); return v; }
  static Value list() { Value v; v.kind_ = Kind::List; return v; }
  static Value map() { Value v; v.kind_ = Kind::Map; return v; }

  Kind kind() const { return kind_; }
  bool is_null() const { return kind_ == Kind::Null; }
  bool as_bool() const { expect(Kind::Bool, "a boolean"); return bool_; }
  double as_number() const { expect(Kind::Number, "a number"); return number_; }
  const std::string &as_string() const { expect(Kind::String, "a string"); return string_; }
  const std::vector<Value> &items() const { expect(Kind::List, "a list"); return items_; }
  const std::vector<std::pair<std::string, Value>> &entries() const {
    expect(Kind::Map, "a mapping");
    return entries_;
  }
  const Value *find(const std::string &key) const {
    expect(Kind::Map, "a mapping");
    for (const auto &entry : entries_)
      if (entry.first == key) return &entry.second;
    return nullptr;
  }
  void push(Value v) { items_.push_back(std::move(v)); }
  void set(std::string key, Value v) {
    for (auto &entry : entries_)
      if (entry.first == key) throw ParamsError("duplicate key '" + key + "'");
    entries_.emplace_back(std::move(key), std::move(v));
  }

 private:
  void expect(Kind kind, const char *what) const {
    if (kind_ != kind) throw ParamsError(std::string("expected ") + what);
  }
  Kind kind_ = Kind::Null;
  bool bool_ = false;
  double number_ = 0.0;
  std::string string_;
  std::vector<Value> items_;
  std::vector<std::pair<std::string, Value>> entries_;
};

namespace detail {

inline std::string trim(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

// Removes a trailing "# comment" that is outside quotes.
inline std::string strip_comment(const std::string &line) {
  char quote = 0;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quote) {
      if (c == quote) quote = 0;
    } else if (c == '"' || c == '\'') {
      quote = c;
    } else if (c == '#' && (i == 0 || std::isspace(static_cast<unsigned char>(line[i - 1])))) {
      return line.substr(0, i);
    }
  }
  return line;
}

inline Value scalar(const std::string &raw) {
  const std::string text = trim(raw);
  if (text.empty() || text == "~" || text == "null" || text == "Null" || text == "NULL")
    return Value();
  if (text == "true" || text == "True" || text == "TRUE") return Value::boolean(true);
  if (text == "false" || text == "False" || text == "FALSE") return Value::boolean(false);
  if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'')) {
    if (text.back() != text.front()) throw ParamsError("unterminated string " + text);
    std::string out;
    for (size_t i = 1; i + 1 < text.size(); ++i) {
      if (text.front() == '"' && text[i] == '\\' && i + 2 < text.size()) {
        const char e = text[++i];
        out += e == 'n' ? '\n' : e == 't' ? '\t' : e;
      } else if (text.front() == '\'' && text[i] == '\'' && text[i + 1] == '\'') {
        out += '\'';
        ++i;
      } else {
        out += text[i];
      }
    }
    return Value::string(out);
  }
  if (text == ".inf" || text == "+.inf") return Value::number(HUGE_VAL);
  if (text == "-.inf") return Value::number(-HUGE_VAL);
  char *end = nullptr;
  errno = 0;
  const double number = std::strtod(text.c_str(), &end);
  if (end != text.c_str() && *end == '\0' && errno == 0 &&
      text.find_first_of("xXpP") == std::string::npos && text != "nan" && text != "inf")
    return Value::number(number);
  for (const char c : {'&', '*', '!', '|', '>', '%', '@', '`'})
    if (text.front() == c) throw ParamsError("unsupported YAML: " + text);
  return Value::string(text);
}

// Flow collections and JSON: [a, b], {k: v}, nested.
class FlowParser {
 public:
  explicit FlowParser(const std::string &text) : s_(text) {}

  Value parse_all() {
    Value v = parse();
    skip();
    if (i_ != s_.size()) throw ParamsError("unexpected text after value: " + s_.substr(i_));
    return v;
  }

 private:
  void skip() {
    while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
  }
  Value parse() {
    skip();
    if (i_ >= s_.size()) throw ParamsError("unexpected end of flow value");
    if (s_[i_] == '[') {
      ++i_;
      Value list = Value::list();
      skip();
      if (i_ < s_.size() && s_[i_] == ']') { ++i_; return list; }
      for (;;) {
        list.push(parse());
        skip();
        if (i_ < s_.size() && s_[i_] == ',') { ++i_; skip(); if (i_ < s_.size() && s_[i_] == ']') { ++i_; return list; } continue; }
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return list; }
        throw ParamsError("expected , or ] in flow sequence");
      }
    }
    if (s_[i_] == '{') {
      ++i_;
      Value map = Value::map();
      skip();
      if (i_ < s_.size() && s_[i_] == '}') { ++i_; return map; }
      for (;;) {
        Value key = token(true);
        skip();
        if (i_ >= s_.size() || s_[i_] != ':') throw ParamsError("expected : in flow mapping");
        ++i_;
        map.set(key.kind() == Value::Kind::String ? key.as_string() : raw_, parse());
        skip();
        if (i_ < s_.size() && s_[i_] == ',') { ++i_; skip(); if (i_ < s_.size() && s_[i_] == '}') { ++i_; return map; } continue; }
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return map; }
        throw ParamsError("expected , or } in flow mapping");
      }
    }
    return token(false);
  }
  Value token(bool key) {
    skip();
    const size_t start = i_;
    if (i_ < s_.size() && (s_[i_] == '"' || s_[i_] == '\'')) {
      const char quote = s_[i_++];
      while (i_ < s_.size() && s_[i_] != quote) i_ += (s_[i_] == '\\' && quote == '"') ? 2 : 1;
      if (i_ >= s_.size()) throw ParamsError("unterminated string");
      ++i_;
    } else {
      while (i_ < s_.size() && s_[i_] != ',' && s_[i_] != ']' && s_[i_] != '}' &&
             !(key && s_[i_] == ':'))
        ++i_;
    }
    raw_ = trim(s_.substr(start, i_ - start));
    return scalar(raw_);
  }

  const std::string &s_;
  size_t i_ = 0;
  std::string raw_;
};

struct Line {
  int indent;
  std::string text;
};

class BlockParser {
 public:
  explicit BlockParser(std::vector<Line> lines) : lines_(std::move(lines)) {}

  Value parse_all() {
    if (lines_.empty()) return Value::map();
    Value v = parse(lines_[0].indent);
    if (pos_ != lines_.size()) throw ParamsError("bad indentation near: " + lines_[pos_].text);
    return v;
  }

 private:
  static bool is_item(const std::string &t) { return t == "-" || t.rfind("- ", 0) == 0; }

  static size_t key_colon(const std::string &t) {
    char quote = 0;
    for (size_t i = 0; i < t.size(); ++i) {
      if (quote) { if (t[i] == quote) quote = 0; continue; }
      if (t[i] == '"' || t[i] == '\'') quote = t[i];
      else if (t[i] == '[' || t[i] == '{') return std::string::npos;
      else if (t[i] == ':' && (i + 1 == t.size() || t[i + 1] == ' ')) return i;
    }
    return std::string::npos;
  }

  static Value inline_value(const std::string &text) {
    const std::string t = trim(text);
    if (!t.empty() && (t.front() == '[' || t.front() == '{')) return FlowParser(t).parse_all();
    return scalar(t);
  }

  Value parse(int indent) {
    if (is_item(lines_[pos_].text)) return parse_list(indent);
    return parse_map(indent);
  }

  // The value of "key:" with nothing after the colon: a nested block, or null.
  Value nested(int parent_indent) {
    if (pos_ < lines_.size()) {
      const Line &next = lines_[pos_];
      if (next.indent > parent_indent) return parse(next.indent);
      if (next.indent == parent_indent && is_item(next.text)) return parse_list(parent_indent);
    }
    return Value();
  }

  Value parse_map(int indent) {
    Value map = Value::map();
    while (pos_ < lines_.size() && lines_[pos_].indent == indent && !is_item(lines_[pos_].text)) {
      const std::string text = lines_[pos_].text;
      const size_t colon = key_colon(text);
      if (colon == std::string::npos) throw ParamsError("expected 'key: value', got: " + text);
      const Value key = scalar(text.substr(0, colon));
      const std::string name = key.kind() == Value::Kind::String ? key.as_string() : trim(text.substr(0, colon));
      const std::string rest = trim(text.substr(colon + 1));
      ++pos_;
      map.set(name, rest.empty() ? nested(indent) : inline_value(rest));
    }
    return map;
  }

  Value parse_list(int indent) {
    Value list = Value::list();
    while (pos_ < lines_.size() && lines_[pos_].indent == indent && is_item(lines_[pos_].text)) {
      const std::string rest = trim(lines_[pos_].text.substr(1));
      if (rest.empty()) {
        ++pos_;
        list.push(nested(indent));
      } else if (key_colon(rest) != std::string::npos) {
        // "- key: value" starts a mapping whose keys sit two columns in.
        lines_[pos_] = Line{indent + 2, rest};
        list.push(parse_map(indent + 2));
      } else {
        ++pos_;
        list.push(inline_value(rest));
      }
    }
    return list;
  }

  std::vector<Line> lines_;
  size_t pos_ = 0;
};

}  // namespace detail

class Params {
 public:
  // Parses params YAML (NULL or empty means no params). Throws ParamsError.
  static Params parse(const char *yaml) {
    Params p;
    if (yaml == nullptr) return p;
    std::vector<detail::Line> lines;
    std::string current;
    const std::string text(yaml);
    size_t start = 0;
    while (start <= text.size()) {
      size_t end = text.find('\n', start);
      if (end == std::string::npos) end = text.size();
      std::string line = detail::strip_comment(text.substr(start, end - start));
      if (!line.empty() && line.back() == '\r') line.pop_back();
      start = end + 1;
      const std::string body = detail::trim(line);
      if (body.empty() || body == "---" || body == "...") continue;
      if (line.find('\t') < line.find_first_not_of(" \t"))
        throw ParamsError("tabs are not allowed for indentation");
      lines.push_back({static_cast<int>(line.find_first_not_of(' ')), body});
    }
    if (lines.empty()) return p;
    if (lines.size() == 1 && detail::scalar(lines[0].text).is_null()) return p;  // "null", "~"
    const std::string &first = lines[0].text;
    if (first.front() == '{' || first.front() == '[') {
      std::string joined;
      for (const auto &l : lines) joined += l.text + " ";
      p.root_ = detail::FlowParser(joined).parse_all();
    } else {
      p.root_ = detail::BlockParser(lines).parse_all();
    }
    if (p.root_.is_null()) p.root_ = Value::map();
    if (p.root_.kind() != Value::Kind::Map) throw ParamsError("params must be a mapping");
    return p;
  }

  const Value &root() const { return root_; }
  bool has(const std::string &key) const { return root_.find(key) != nullptr; }

  double number(const std::string &key, double fallback) const {
    const Value *v = root_.find(key);
    if (v == nullptr || v->is_null()) return fallback;
    if (v->kind() != Value::Kind::Number) throw ParamsError("'" + key + "' must be a number");
    return v->as_number();
  }

  bool boolean(const std::string &key, bool fallback) const {
    const Value *v = root_.find(key);
    if (v == nullptr || v->is_null()) return fallback;
    if (v->kind() != Value::Kind::Bool) throw ParamsError("'" + key + "' must be true or false");
    return v->as_bool();
  }

  std::string string(const std::string &key, const std::string &fallback) const {
    const Value *v = root_.find(key);
    if (v == nullptr || v->is_null()) return fallback;
    if (v->kind() != Value::Kind::String) throw ParamsError("'" + key + "' must be a string");
    return v->as_string();
  }

  // A list of `size` numbers (any size when size is 0); a single number is
  // repeated `size` times. Returns `fallback` when the key is absent.
  std::vector<double> numbers(const std::string &key, size_t size,
                              std::vector<double> fallback = {}) const {
    const Value *v = root_.find(key);
    if (v == nullptr || v->is_null()) return fallback;
    std::vector<double> out;
    if (v->kind() == Value::Kind::Number && size > 0) {
      out.assign(size, v->as_number());
      return out;
    }
    if (v->kind() != Value::Kind::List) throw ParamsError("'" + key + "' must be a list of numbers");
    for (const Value &item : v->items()) {
      if (item.kind() != Value::Kind::Number) throw ParamsError("'" + key + "' must hold numbers");
      out.push_back(item.as_number());
    }
    if (size > 0 && out.size() != size)
      throw ParamsError("'" + key + "' needs " + std::to_string(size) + " values, got " +
                        std::to_string(out.size()));
    return out;
  }

 private:
  Value root_ = Value::map();
};

}  // namespace moravec
