#ifndef _UTILS_HPP
#define _UTILS_HPP

#include "image.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <optional>

namespace fs = std::filesystem;

/**
 * @brief Fixed class label order — must match PHP's CLASS_LABELS constant.
 * @details Index of each label is the class index used in training targets.
 */
static const std::vector<std::string> CLASS_LABELS = {
    "empty",
    "wp", "wn", "wb", "wr", "wq", "wk",
    "bp", "bn", "bb", "br", "bq", "bk",
};

/**
 * @brief Converts a string to lowercase.
 * @param value Input string.
 * @return Lowercase copy.
 */
std::string toLower(std::string value);

/**
 * @brief Trims leading and trailing ASCII whitespace from a string.
 * @param s Input string.
 * @return Trimmed copy.
 */
std::string trim(std::string s);

/**
 * @brief Checks if a label is a known class label.
 * @param label Input label.
 * @return True if the label is known, false otherwise.
 */
bool isKnownClassLabel(const std::string& label);

/**
 * @brief Loads a PNG image, resizes to imageSize x imageSize, and normalizes.
 * @param path      Image file path.
 * @param imageSize Target square dimension.
 * @return Flattened row-major normalized pixel vector.
 */
std::vector<float> imageToVector(const fs::path& path, int imageSize);

/**
 * @brief Returns true for paths that have a .png extension (case-insensitive).
 * @param path Candidate file path.
 * @return True when extension is .png.
 */
bool isPngFile(const fs::path& path);

/**
 * @brief Parses common boolean CLI representations.
 * @param rawValue Raw argument value.
 * @param optionName Logical option name for diagnostics.
 * @return Parsed boolean value.
 * @throws std::invalid_argument on unknown value.
 */
bool parseBoolOption(const std::string& rawValue, const std::string& optionName);

/**
 * @brief Parses a comma-separated list of positive integers.
 * @param value Source string, for example "128,64".
 * @param optionName Option name used in error messages.
 * @return Parsed integer list.
 * @throws std::invalid_argument on invalid tokens or empty output list.
 */
std::vector<int> parseCsvInt(const std::string& value, const std::string& optionName);

/**
 * @brief Parses a comma-separated list of floats.
 * @param value Source string, for example "0.5,1.0".
 * @param optionName Option name used in error messages.
 * @return Parsed float list.
 * @throws std::invalid_argument on invalid tokens or empty output list.
 */
std::vector<float> parseCsvFloat(const std::string& value, const std::string& optionName);

/**
 * @brief Options controlling board preprocessing and 8x8 cell extraction.
 */
struct BoardCellExtractionOptions {
    int  outputCellSize = 64;             ///< Final cell size after preprocessing.
    bool applyDeskew = false;             ///< Apply AutoDeskew before splitting.
    bool applyTrim = true;                ///< Apply white/black trim pipeline.
    bool toBlackWhite = true;             ///< Convert to black and white before splitting.
    float blackLevel = 0.5f;             ///< Black level threshold for binarization.
};

/**
 * @brief Loads a board image and splits it into 64 cells in row-major order.
 * @param imagePath Path to board image.
 * @param options Extraction and preprocessing options.
 * @return Vector of 64 cell images.
 */
std::vector<Ditofe::Image> extractBoardCells(const fs::path& imagePath,
    const BoardCellExtractionOptions& options);

/**
 * @brief Converts board FEN/EPD placement token to per-cell class labels.
 * @param value Full FEN/EPD line or placement token.
 * @return 64 labels in row-major order.
 */
std::array<std::string, 64> parseBoardPlacement(const std::string& value);

/**
 * @brief Converts an 8x8 board of class labels into FEN placement string.
 * @param board Board labels in row-major order.
 * @return FEN placement section.
 */
std::string boardLabelsToFen(const std::array<std::array<std::string, 8>, 8>& board);

/**
 * @brief One labeled dataset sample.
 */
struct DatasetSample {
    std::vector<float> features; ///< Normalized feature vector.
    int label = 0;               ///< Class index in CLASS_LABELS.
    fs::path path;               ///< Source image file path.
};

/**
 * @brief Train/validation split containers.
 */
struct DatasetSplit {
    std::vector<std::vector<float>> trainInputs;
    std::vector<int>                trainTargets;
    std::vector<std::vector<float>> valInputs;
    std::vector<int>                valTargets;
};

/**
 * @brief Loads labeled samples from dataset root in CLASS_LABELS order.
 * @param datasetDir Dataset directory with class subfolders.
 * @return Loaded labeled samples.
 */
std::vector<DatasetSample> loadDatasetSamples(const fs::path& datasetDir);

/**
 * @brief Shuffles and splits samples into train/validation groups.
 * @param samples Input sample list.
 * @param rng Random generator used for shuffle.
 * @return Split sample vectors.
 */
DatasetSplit splitDatasetSamples(const std::vector<DatasetSample>& samples,
    std::mt19937& rng);

struct DatasetDirectoryStructure {
    fs::path root;
    fs::path light;
    fs::path dark;
    std::map<std::string, fs::path> lightClassDirs;
    std::map<std::string, fs::path> darkClassDirs;
};

DatasetDirectoryStructure createDatasetDirectory(const fs::path& datasetDir, bool clean);

struct AnnotationInfo {
    std::string format;
    std::string value;
    fs::path path;
};

std::optional<AnnotationInfo> findBoardAnnotation(const fs::path& imagePath);

int calculateThreshold(const Ditofe::Image& cell, float blackLevel);

#endif // _UTILS_HPP