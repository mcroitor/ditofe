#ifndef ARGUMENTS_HPP
#define ARGUMENTS_HPP

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace Ditofe {

    /**
     * @brief Command-line argument parsing and validation.
     * 
     * Provides a simple interface for defining expected arguments, parsing
     * them from the command line, and validating their values. Supports
     * required/optional arguments, default values, and type conversion.
     */
    class Arguments {
    public:
        /**
         * @brief Argument definition descriptor.
         */
        struct Definition {
            /** @brief Optional short option name, for example `h` for `-h`. */
            std::optional<std::string> shortName;

            /** @brief Optional long option name, for example `help` for `--help`. */
            std::optional<std::string> longName;

            /** @brief Human-readable option description used in help output. */
            std::string description;

            /** @brief Whether the option is required. */
            bool required = false;

            /** @brief Default value used when option is not provided. */
            std::optional<std::string> defaultValue;
        };

        /** @brief Shortcut alias for argument definitions map. */
        using Definitions = std::unordered_map<std::string, Definition>;

        /** @brief Shortcut alias for parsed values map. */
        using Values = std::unordered_map<std::string, std::optional<std::string>>;

        /**
         * @brief Sets full argument definitions and resets parsed values.
         * @param arguments Full argument definitions map.
         * @return void
         */
        static void Set(const Definitions& arguments);

        /**
         * @brief Appends or replaces a single argument definition.
         * @param name Logical argument key.
         * @param definition Argument definition payload.
         * @return void
         */
        static void Append(const std::string& name, const Definition& definition);

        /**
         * @brief Gets one argument definition by name.
         * @param name Logical argument key.
         * @return std::optional<Definition> Requested definition if present.
         */
        static std::optional<Definition> Get(const std::string& name);

        /**
         * @brief Gets parsed value for one argument.
         * @param name Logical argument key.
         * @return std::optional<std::string> Parsed value or nullopt.
         */
        static std::optional<std::string> GetValue(const std::string& name);

        /**
         * @brief Gets all registered argument definitions.
         * @return const Definitions& Definitions map.
         */
        static const Definitions& All();

        /**
         * @brief Gets all parsed argument values.
         * @return const Values& Parsed values map.
         */
        static const Values& ParsedValues();

        /**
         * @brief Generates short options specification string.
         * @return std::string Short options string.
         */
        static std::string ShortOptions();

        /**
         * @brief Generates long options specification list.
         * @return std::vector<std::string> Long options list.
         */
        static std::vector<std::string> LongOptions();

        /**
         * @brief Generates help text for all registered options.
         * @return std::string Help text.
         */
        static std::string Help();

        /**
         * @brief Resolves logical argument name by short/long option token.
         * @param option Option token without dashes.
         * @return std::optional<std::string> Logical argument name if found.
         */
        static std::optional<std::string> GetArgumentName(const std::string& option);

        /**
         * @brief Returns names of required arguments.
         * @return std::vector<std::string> Required argument names.
         */
        static std::vector<std::string> GetRequiredArguments();

        /**
         * @brief Validates that all required arguments are present.
         * @param result Parsed raw options map.
         * @return void
         */
        static void ValidateRequired(const std::unordered_map<std::string, std::optional<std::string>>& result);

        /**
         * @brief Parses command-line arguments and stores resolved values.
         * @param argc Number of argv entries.
         * @param argv Command-line entries.
         * @return std::unordered_map<std::string, std::optional<std::string>> Raw parsed options.
         */
        static std::unordered_map<std::string, std::optional<std::string>> Parse(int argc, char** argv);

    private:
        static Definitions _args;
        static Values _values;
    };

}

#endif // ARGUMENTS_HPP