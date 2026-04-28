#include "arguments.hpp"

#include <sstream>
#include <stdexcept>

namespace Ditofe {

Arguments::Definitions Arguments::_args = {};
Arguments::Values Arguments::_values = {};

void Arguments::Set(const Definitions& arguments)
{
    _args = arguments;
    _values.clear();

    for (const auto& [name, def] : _args) {
        _values[name] = def.defaultValue;
    }
}

void Arguments::Append(const std::string& name, const Definition& definition)
{
    _args[name] = definition;
    _values[name] = definition.defaultValue;
}

std::optional<Arguments::Definition> Arguments::Get(const std::string& name)
{
    auto it = _args.find(name);
    if (it == _args.end()) {
        return std::nullopt;
    }

    return it->second;
}

std::optional<std::string> Arguments::GetValue(const std::string& name)
{
    auto it = _values.find(name);
    if (it == _values.end()) {
        return std::nullopt;
    }

    return it->second;
}

const Arguments::Definitions& Arguments::All()
{
    return _args;
}

const Arguments::Values& Arguments::ParsedValues()
{
    return _values;
}

std::string Arguments::ShortOptions()
{
    std::string shortOpts;

    for (const auto& [name, def] : _args) {
        (void)name;
        if (!def.shortName.has_value() || def.shortName->empty()) {
            continue;
        }

        shortOpts += *def.shortName;
        if (def.required) {
            shortOpts += ':';
        } else if (def.defaultValue.has_value()) {
            shortOpts += "::";
        }
    }

    return shortOpts;
}

std::vector<std::string> Arguments::LongOptions()
{
    std::vector<std::string> longOpts;
    longOpts.reserve(_args.size());

    for (const auto& [name, def] : _args) {
        (void)name;
        if (!def.longName.has_value() || def.longName->empty()) {
            continue;
        }

        std::string opt = *def.longName;
        if (def.required) {
            opt += ':';
        } else if (def.defaultValue.has_value()) {
            opt += "::";
        }
        longOpts.push_back(opt);
    }

    return longOpts;
}

std::string Arguments::Help()
{
    std::ostringstream out;
    out << "Options:\n";

    for (const auto& [name, def] : _args) {
        (void)name;
        std::string shortText = "   ";
        if (def.shortName.has_value() && !def.shortName->empty()) {
            shortText = "-" + *def.shortName + ",";
        }

        std::string longText;
        if (def.longName.has_value() && !def.longName->empty()) {
            longText = "--" + *def.longName;
        }

        out << "  " << shortText << " " << longText << "\t" << def.description << "\n";
    }

    return out.str();
}

std::optional<std::string> Arguments::GetArgumentName(const std::string& option)
{
    for (const auto& [name, def] : _args) {
        if (def.shortName.has_value() && *def.shortName == option) {
            return name;
        }
        if (def.longName.has_value() && *def.longName == option) {
            return name;
        }
    }

    return std::nullopt;
}

std::vector<std::string> Arguments::GetRequiredArguments()
{
    std::vector<std::string> required;
    required.reserve(_args.size());

    for (const auto& [name, def] : _args) {
        if (def.required) {
            required.push_back(name);
        }
    }

    return required;
}

void Arguments::ValidateRequired(const std::unordered_map<std::string, std::optional<std::string>>& result)
{
    const auto required = GetRequiredArguments();

    for (const auto& requiredArg : required) {
        const auto defIt = _args.find(requiredArg);
        if (defIt == _args.end()) {
            continue;
        }

        const auto& def = defIt->second;
        bool isPresent = false;

        if (def.shortName.has_value()) {
            auto it = result.find(*def.shortName);
            if (it != result.end()) {
                isPresent = true;
            }
        }

        if (!isPresent && def.longName.has_value()) {
            auto it = result.find(*def.longName);
            if (it != result.end()) {
                isPresent = true;
            }
        }

        if (!isPresent) {
            throw std::invalid_argument("Missing required argument: " + requiredArg);
        }
    }
}

std::unordered_map<std::string, std::optional<std::string>> Arguments::Parse(int argc, char** argv)
{
    std::unordered_map<std::string, std::optional<std::string>> result;

    for (int i = 1; i < argc; ++i) {
        std::string token = argv[i] != nullptr ? argv[i] : "";
        if (token.empty()) {
            continue;
        }

        if (token.rfind("--", 0) == 0) {
            std::string opt = token.substr(2);
            std::optional<std::string> value = std::nullopt;

            const std::size_t eqPos = opt.find('=');
            if (eqPos != std::string::npos) {
                value = opt.substr(eqPos + 1);
                opt = opt.substr(0, eqPos);
            } else if ((i + 1) < argc) {
                std::string next = argv[i + 1] != nullptr ? argv[i + 1] : "";
                if (!next.empty() && next.rfind("-", 0) != 0) {
                    value = next;
                    ++i;
                }
            }

            if (!value.has_value()) {
                value = std::string("1");
            }
            result[opt] = value;
            continue;
        }

        if (token.rfind("-", 0) == 0 && token.size() >= 2) {
            std::string opt = token.substr(1, 1);
            std::optional<std::string> value = std::nullopt;

            if (token.size() > 2) {
                value = token.substr(2);
            } else if ((i + 1) < argc) {
                std::string next = argv[i + 1] != nullptr ? argv[i + 1] : "";
                if (!next.empty() && next.rfind("-", 0) != 0) {
                    value = next;
                    ++i;
                }
            }

            if (!value.has_value()) {
                value = std::string("1");
            }
            result[opt] = value;
        }
    }

    ValidateRequired(result);

    for (const auto& [key, value] : result) {
        const auto argName = GetArgumentName(key);
        if (argName.has_value()) {
            _values[*argName] = value;
        }
    }

    return result;
}

} // namespace Ditofe
