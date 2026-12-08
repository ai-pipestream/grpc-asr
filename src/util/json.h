#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

// A small JSON reader for the two places this service has to read JSON
// someone else wrote: the verbose_json answer of an OpenAI-compatible
// transcription endpoint (engine/remote_engine.cpp) and the header and
// config of published model weights (engine/safetensors.cpp,
// engine/audio_event_model.cpp). Nothing of this service's own wire or
// state is JSON; see docs/guidelines.md.
namespace asr::json {

// ---------------------------------------------------------------------------
// Minimal RFC 8259 recursive-descent JSON parser.
// ---------------------------------------------------------------------------
struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data{nullptr};

    bool is_object() const { return std::holds_alternative<Object>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }

    const Object& as_object() const { return std::get<Object>(data); }
    const Array& as_array() const { return std::get<Array>(data); }
    const std::string& as_string() const { return std::get<std::string>(data); }
    double as_number() const { return std::get<double>(data); }

    const JsonValue* find(std::string_view key) const {
        if (!is_object()) {
            return nullptr;
        }
        const auto& obj = as_object();
        const auto it = obj.find(std::string(key));
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
  public:
    explicit JsonParser(std::string_view input) : in_(input) {}

    std::optional<JsonValue> parse() {
        skip_ws();
        auto val = parse_value(0);
        if (!val.has_value()) {
            return std::nullopt;
        }
        skip_ws();
        if (pos_ != in_.size()) {
            return std::nullopt;
        }
        return val;
    }

  private:
    static constexpr int kMaxDepth = 32;

    void skip_ws() {
        while (pos_ < in_.size()) {
            const char c = in_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7FU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0x10FFFFU) {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }

    std::optional<uint16_t> parse_hex4() {
        if (pos_ + 4 > in_.size()) {
            return std::nullopt;
        }
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = in_[pos_++];
            v = static_cast<uint16_t>(v << 4);
            if (c >= '0' && c <= '9') {
                v = static_cast<uint16_t>(v | (c - '0'));
            } else if (c >= 'a' && c <= 'f') {
                v = static_cast<uint16_t>(v | (c - 'a' + 10));
            } else if (c >= 'A' && c <= 'F') {
                v = static_cast<uint16_t>(v | (c - 'A' + 10));
            } else {
                return std::nullopt;
            }
        }
        return v;
    }

    std::optional<std::string> parse_string() {
        if (pos_ >= in_.size() || in_[pos_] != '"') {
            return std::nullopt;
        }
        ++pos_;
        std::string out;
        while (pos_ < in_.size()) {
            const unsigned char c = static_cast<unsigned char>(in_[pos_++]);
            if (c == '"') {
                return out;
            }
            if (c < 0x20U) {
                return std::nullopt;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= in_.size()) {
                return std::nullopt;
            }
            const char esc = in_[pos_++];
            switch (esc) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(esc);
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    const auto hi = parse_hex4();
                    if (!hi.has_value()) {
                        return std::nullopt;
                    }
                    uint32_t cp = *hi;
                    if (cp >= 0xD800U && cp <= 0xDBFFU) {
                        if (pos_ + 2 > in_.size() || in_[pos_] != '\\' || in_[pos_ + 1] != 'u') {
                            return std::nullopt;
                        }
                        pos_ += 2;
                        const auto lo = parse_hex4();
                        if (!lo.has_value() || *lo < 0xDC00U || *lo > 0xDFFFU) {
                            return std::nullopt;
                        }
                        cp = 0x10000U + ((cp - 0xD800U) << 10) + (*lo - 0xDC00U);
                    } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                        return std::nullopt;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return std::nullopt;
            }
        }
        return std::nullopt;
    }

    std::optional<double> parse_number() {
        const size_t start = pos_;
        if (pos_ < in_.size() && in_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= in_.size()) {
            return std::nullopt;
        }
        if (in_[pos_] == '0') {
            ++pos_;
        } else if (in_[pos_] >= '1' && in_[pos_] <= '9') {
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return std::nullopt;
        }
        if (pos_ < in_.size() && in_[pos_] == '.') {
            ++pos_;
            if (pos_ >= in_.size() || in_[pos_] < '0' || in_[pos_] > '9') {
                return std::nullopt;
            }
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < in_.size() && (in_[pos_] == 'e' || in_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < in_.size() && (in_[pos_] == '+' || in_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= in_.size() || in_[pos_] < '0' || in_[pos_] > '9') {
                return std::nullopt;
            }
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
                ++pos_;
            }
        }
        double value = 0.0;
        const auto [ptr, ec] = std::from_chars(in_.data() + start, in_.data() + pos_, value);
        if (ec != std::errc{} || ptr != in_.data() + pos_ || !std::isfinite(value)) {
            return std::nullopt;
        }
        return value;
    }

    std::optional<JsonValue> parse_value(int depth) {
        if (depth > kMaxDepth) {
            return std::nullopt;
        }
        skip_ws();
        if (pos_ >= in_.size()) {
            return std::nullopt;
        }
        const char c = in_[pos_];
        if (c == '"') {
            auto s = parse_string();
            if (!s.has_value()) {
                return std::nullopt;
            }
            return JsonValue{*std::move(s)};
        }
        if (c == '{') {
            ++pos_;
            JsonValue::Object obj;
            skip_ws();
            if (pos_ < in_.size() && in_[pos_] == '}') {
                ++pos_;
                return JsonValue{std::move(obj)};
            }
            while (true) {
                skip_ws();
                auto key = parse_string();
                if (!key.has_value()) {
                    return std::nullopt;
                }
                skip_ws();
                if (pos_ >= in_.size() || in_[pos_] != ':') {
                    return std::nullopt;
                }
                ++pos_;
                auto val = parse_value(depth + 1);
                if (!val.has_value()) {
                    return std::nullopt;
                }
                obj[*std::move(key)] = *std::move(val);
                skip_ws();
                if (pos_ < in_.size() && in_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < in_.size() && in_[pos_] == '}') {
                    ++pos_;
                    return JsonValue{std::move(obj)};
                }
                return std::nullopt;
            }
        }
        if (c == '[') {
            ++pos_;
            JsonValue::Array arr;
            skip_ws();
            if (pos_ < in_.size() && in_[pos_] == ']') {
                ++pos_;
                return JsonValue{std::move(arr)};
            }
            while (true) {
                auto elem = parse_value(depth + 1);
                if (!elem.has_value()) {
                    return std::nullopt;
                }
                arr.push_back(*std::move(elem));
                skip_ws();
                if (pos_ < in_.size() && in_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < in_.size() && in_[pos_] == ']') {
                    ++pos_;
                    return JsonValue{std::move(arr)};
                }
                return std::nullopt;
            }
        }
        if (c == 't' && in_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonValue{true};
        }
        if (c == 'f' && in_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonValue{false};
        }
        if (c == 'n' && in_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue{nullptr};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            auto num = parse_number();
            if (!num.has_value()) {
                return std::nullopt;
            }
            return JsonValue{*num};
        }
        return std::nullopt;
    }

    std::string_view in_;
    size_t pos_ = 0;
};

}  // namespace asr::json
