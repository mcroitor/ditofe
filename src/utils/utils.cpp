#include "utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <fstream>
#include <iostream>

using Ditofe::Image;

std::string toLower(std::string value)
{
    for (char& c : value) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return value;
}

bool isKnownClassLabel(const std::string& label) {
    const std::string lowerLabel = toLower(label);
    for (const auto& classLabel : CLASS_LABELS) {
        if (lowerLabel == classLabel) {
            return true;
        }
    }
    return false;
}

std::string trim(std::string s) {
    const auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return "";
    }
    s.erase(0, start);
    s.erase(s.find_last_not_of(" \t\r\n") + 1);
    return s;
}

std::vector<float> imageToVector(const fs::path& path) {
    Image img = Image::Load(path.string());
    return img.ToNormalizedArray();
}

bool isPngFile(const fs::path& path) {
    std::string ext = toLower(path.extension().string());
    return ext == ".png";
}

bool parseBoolOption(const std::string& rawValue, const std::string& optionName) {
    const std::string value = toLower(trim(rawValue));
    if (value == "1" || value == "true" || value == "yes" || value == "on") {
        return true;
    }
    if (value == "0" || value == "false" || value == "no" || value == "off") {
        return false;
    }

    throw std::invalid_argument(
        "Invalid boolean value for --" + optionName + ": " + rawValue +
        ". Expected one of: 1,0,true,false,yes,no,on,off");
}

std::vector<int> parseCsvInt(const std::string& value, const std::string& optionName) {
    std::vector<int> result;
    std::string token;

    for (size_t i = 0, start = 0; i <= value.size(); ++i) {
        if (i == value.size() || value[i] == ',') {
            token = trim(value.substr(start, i - start));
            start = i + 1;

            if (token.empty()) {
                continue;
            }

            for (char c : token) {
                if (!std::isdigit(static_cast<unsigned char>(c))) {
                    throw std::invalid_argument(
                        "Option --" + optionName + " must be a comma-separated list of positive integers.");
                }
            }

            const int parsed = std::stoi(token);
            if (parsed <= 0) {
                throw std::invalid_argument(
                    "Option --" + optionName + " must contain values greater than zero.");
            }

            result.push_back(parsed);
        }
    }

    if (result.empty()) {
        throw std::invalid_argument("Option --" + optionName + " cannot be empty.");
    }

    return result;
}

std::vector<float> parseCsvFloat(const std::string& value, const std::string& optionName) {
    std::vector<float> result;
    std::string token;

    for (size_t i = 0, start = 0; i <= value.size(); ++i) {
        if (i == value.size() || value[i] == ',') {
            token = trim(value.substr(start, i - start));
            start = i + 1;

            if (token.empty()) {
                continue;
            }

            for (char c : token) {
                if (!std::isdigit(static_cast<unsigned char>(c)) && c != '.' && c != '-') {
                    throw std::invalid_argument(
                        "Option --" + optionName + " must be a comma-separated list of floats.");
                }
            }

            const int parsed = std::stoi(token);
            if (parsed <= 0) {
                throw std::invalid_argument(
                    "Option --" + optionName + " must contain values greater than zero.");
            }

            result.push_back(parsed);
        }
    }

    if (result.empty()) {
        throw std::invalid_argument("Option --" + optionName + " cannot be empty.");
    }

    return result;
}

std::vector<Image> extractBoardCells(const fs::path& imagePath,
    const BoardCellExtractionOptions& options) {

    Image boardImage = Image::Load(imagePath.string());

    if(options.toBlackWhite) {
        auto threshold = calculateThreshold(boardImage, options.blackLevel);
        boardImage = boardImage.ToBlackWhite(threshold);
    }

    if (options.applyDeskew) {
        boardImage = boardImage.AutoDeskew();
    }

    if (options.applyTrim) {
        boardImage = boardImage.Trim(Image::PIXEL_WHITE, 3, 3);
        boardImage = boardImage.Trim(Image::PIXEL_BLACK, 1, 1);
        boardImage = boardImage.Trim(Image::PIXEL_WHITE, 0, 0);
        boardImage = boardImage.Trim(Image::PIXEL_BLACK, 0, 0);
    }

    std::vector<Image> cells = boardImage.Grid(8, 8);

    for (auto& cell : cells) {
        cell = cell.Resize(options.outputCellSize, options.outputCellSize);
    }

    return cells;
}

namespace {
    std::string fenCharToLabel(char value) {
        switch (value) {
        case 'P': return "wp";
        case 'N': return "wn";
        case 'B': return "wb";
        case 'R': return "wr";
        case 'Q': return "wq";
        case 'K': return "wk";
        case 'p': return "bp";
        case 'n': return "bn";
        case 'b': return "bb";
        case 'r': return "br";
        case 'q': return "bq";
        case 'k': return "bk";
        default:
            throw std::runtime_error(std::string("Unsupported FEN piece symbol: ") + value);
        }
    }

    char labelToFenChar(const std::string& label) {
        if (label == "wp") return 'P';
        if (label == "wn") return 'N';
        if (label == "wb") return 'B';
        if (label == "wr") return 'R';
        if (label == "wq") return 'Q';
        if (label == "wk") return 'K';
        if (label == "bp") return 'p';
        if (label == "bn") return 'n';
        if (label == "bb") return 'b';
        if (label == "br") return 'r';
        if (label == "bq") return 'q';
        if (label == "bk") return 'k';
        return '?';
    }
}

std::array<std::string, 64> parseBoardPlacement(const std::string& value) {
    const std::string placement = trim(value.substr(0, value.find(' ')));
    if (placement.empty()) {
        throw std::runtime_error("Board annotation is empty.");
    }

    std::array<std::string, 64> labels{};
    size_t index = 0;
    int row = 0;
    int col = 0;

    for (const char token : placement) {
        if (token == '/') {
            if (col != 8) {
                throw std::runtime_error("Invalid board annotation: rank width is not 8.");
            }
            ++row;
            col = 0;
            continue;
        }

        if (token >= '1' && token <= '8') {
            const int emptyCount = token - '0';
            for (int offset = 0; offset < emptyCount; ++offset) {
                if (row >= 8 || col >= 8 || index >= labels.size()) {
                    throw std::runtime_error("Invalid board annotation: too many squares.");
                }
                labels[index++] = "empty";
                ++col;
            }
            continue;
        }

        if (row >= 8 || col >= 8 || index >= labels.size()) {
            throw std::runtime_error("Invalid board annotation: too many squares.");
        }

        labels[index++] = fenCharToLabel(token);
        ++col;
    }

    if (row != 7 || col != 8 || index != labels.size()) {
        throw std::runtime_error("Invalid board annotation: expected exactly 64 squares across 8 ranks.");
    }

    return labels;
}

std::string boardLabelsToFen(const std::array<std::array<std::string, 8>, 8>& board) {
    std::string fen;

    for (int row = 0; row < 8; ++row) {
        int emptyCount = 0;
        for (int col = 0; col < 8; ++col) {
            const std::string& label = board[static_cast<size_t>(row)][static_cast<size_t>(col)];
            if (label == "empty") {
                ++emptyCount;
                continue;
            }

            if (emptyCount > 0) {
                fen += std::to_string(emptyCount);
                emptyCount = 0;
            }

            fen += labelToFenChar(label);
        }

        if (emptyCount > 0) {
            fen += std::to_string(emptyCount);
        }
        if (row < 7) {
            fen += '/';
        }
    }

    return fen;
}

std::vector<DatasetSample> loadDatasetSamples(const fs::path& datasetDir) {
    std::vector<DatasetSample> samples;
    for (int classIdx = 0; classIdx < static_cast<int>(CLASS_LABELS.size()); ++classIdx) {
        const fs::path classDir = datasetDir / CLASS_LABELS[static_cast<size_t>(classIdx)];
        if (!fs::exists(classDir) || !fs::is_directory(classDir)) {
            throw std::runtime_error("Missing class directory: " + classDir.string());
        }

        for (const auto& entry : fs::directory_iterator(classDir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            if (!isPngFile(entry.path())) {
                continue;
            }

            try {
                samples.push_back({ imageToVector(entry.path()), classIdx, entry.path() });
            }
            catch (...) {
                // Keep behavior compatible: unreadable images are skipped.
            }
        }
    }

    if (samples.empty()) {
        throw std::runtime_error("No training samples loaded from: " + datasetDir.string());
    }

    return samples;
}

DatasetSplit splitDatasetSamples(const std::vector<DatasetSample>& samples,
    std::mt19937& rng) {
    const int n = static_cast<int>(samples.size());
    std::vector<int> indices(static_cast<size_t>(n));
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);

    const int valCount = std::max(1, n / 5); // 20% for validation, at least 1 sample
    const int trainCount = n - valCount;

    DatasetSplit result;
    result.trainInputs.reserve(static_cast<size_t>(trainCount));
    result.trainTargets.reserve(static_cast<size_t>(trainCount));
    result.valInputs.reserve(static_cast<size_t>(valCount));
    result.valTargets.reserve(static_cast<size_t>(valCount));

    for (int k = 0; k < n; ++k) {
        const int idx = indices[static_cast<size_t>(k)];
        if (k < trainCount) {
            result.trainInputs.push_back(samples[static_cast<size_t>(idx)].features);
            result.trainTargets.push_back(samples[static_cast<size_t>(idx)].label);
        }
        else {
            result.valInputs.push_back(samples[static_cast<size_t>(idx)].features);
            result.valTargets.push_back(samples[static_cast<size_t>(idx)].label);
        }
    }

    return result;
}

DatasetDirectoryStructure createDatasetDirectory(const fs::path& datasetDir, bool clean) {
    if (fs::exists(datasetDir)) {
        if (!fs::is_directory(datasetDir)) {
            throw std::runtime_error("Dataset path exists but is not a directory: " + datasetDir.string());
        }
        if (clean) {
            fs::remove_all(datasetDir);
        }
    }

    DatasetDirectoryStructure structure;

    structure.root = datasetDir;
    structure.light = datasetDir / "light";
    structure.dark = datasetDir / "dark";
    
    fs::create_directories(datasetDir);
    fs::create_directories(structure.light);
    fs::create_directories(structure.dark);

    for (const std::string& label : CLASS_LABELS) {
        structure.lightClassDirs[label] = structure.light / label;
        structure.darkClassDirs[label] = structure.dark / label;

        fs::create_directories(structure.lightClassDirs[label]);
        fs::create_directories(structure.darkClassDirs[label]);
    }

    return structure;
}

std::optional<AnnotationInfo> findBoardAnnotation(const fs::path& imagePath)
{
    const std::map<std::string, std::string> sidecars = {
        {".fen", "fen"},
        {".epd", "epd"},
        {".txt", "text"},
    };

    auto imageParent = imagePath.parent_path();
    auto imageStem = imagePath.stem().string();

    for (const auto& [extension, format] : sidecars) {
        const fs::path annotationPath = imageParent / (imageStem + extension);
        if (!fs::exists(annotationPath) || !fs::is_regular_file(annotationPath)) {
            continue;
        }

        std::ifstream stream(annotationPath);
        if (!stream.is_open()) {
            throw std::runtime_error("Failed to open annotation file: " + annotationPath.string());
        }

        std::string line;
        while (std::getline(stream, line)) {
            line = trim(line);
            if (!line.empty()) {
                return AnnotationInfo{ format, line, annotationPath };
            }
        }

        throw std::runtime_error("Annotation file is empty: " + annotationPath.string());
    }

    return std::nullopt;
}

int calculateThreshold(const Ditofe::Image& cell, float blackLevel) {
    int minPixelColor = 0xFF;
    int maxPixelColor = 0x00;

    for (int y = 0; y < cell.GetHeight(); ++y) {
        for (int x = 0; x < cell.GetWidth(); ++x) {
            const int pixelColor = cell.GetPixel(x, y);
            if (pixelColor < minPixelColor) {
                minPixelColor = pixelColor;
            }
            if (pixelColor > maxPixelColor) {
                maxPixelColor = pixelColor;
            }
        }
    }

    const int range = maxPixelColor - minPixelColor;
    const int threshold = minPixelColor + static_cast<int>(range * blackLevel);
    return threshold;
}
