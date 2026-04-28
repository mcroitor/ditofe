#ifndef IMAGE_HPP
#define IMAGE_HPP

#include <string>
#include <vector>
#include <array>
#include <cmath>
#include <cstdint>

namespace Ditofe {

    /**
     * @brief Image processing class using libjpeg-turbo and libpng.
     * 
     * Stores grayscale 8-bit images in memory. Provides resize, trim, deskew,
     * and feature extraction operations with move semantics for efficiency.
     */
    class Image {
    private:
        std::vector<uint8_t> _data;  ///< Grayscale pixel data (8-bit per pixel)
        int _width = 0;
        int _height = 0;

        // Private helper methods for trim operations
        int _getLeftMargin(int trimColor) const;
        int _getRightMargin(int trimColor) const;
        int _getTopMargin(int trimColor) const;
        int _getBottomMargin(int trimColor) const;

        // Private helper methods for deskew
        Image _prepareForDeskewEstimation() const;
        float _findBestDeskewAngle(float minAngle, float maxAngle, float step, int backgroundColor) const;
        float _projectionSharpnessScore() const;
        Image _rotateNearestNeighbor(float angle, int backgroundColor) const;

        // Internal helper
        void _create(int width, int height);
    public:
        static constexpr uint8_t PIXEL_WHITE = 0xFF;
        static constexpr uint8_t PIXEL_BLACK = 0x00;
        static constexpr uint8_t PIXEL_GRAY = 0x80;
        static constexpr uint8_t PIXEL_LIGHTGRAY = 0xC0;
        static constexpr uint8_t PIXEL_DARKGRAY = 0x40;

        static constexpr int SPECKLE_SIZE = 5;
        static constexpr int SPREAD_RADIUS = 3;

        // Constructors (rely on default move/copy semantics)
        Image() = default;
        ~Image() = default;
        Image(const Image&) = default;
        Image& operator=(const Image&) = default;
        Image(Image&&) noexcept = default;
        Image& operator=(Image&&) noexcept = default;

        // File I/O
        static Image Load(const std::string& path);
        void Save(const std::string& path) const;

        // Basic properties
        int GetWidth() const;
        int GetHeight() const;
        uint8_t GetPixel(int x, int y) const;
        void SetPixel(int x, int y, uint8_t color);

        // Core transformations
        Image Crop(const std::array<int, 4>& bbox) const;
        Image Clone() const;
        Image Grayscale() const;
        Image ToBlackWhite(int threshold = PIXEL_GRAY) const;
        Image Spread(int radius = 1) const;
        Image Resize(int newWidth, int newHeight) const;
        Image RemoveSpeckles(int size) const;

        // Trim operations
        Image TrimLeft(int trimColor = PIXEL_WHITE, int spreadRadius = SPREAD_RADIUS, int speckleSize = SPECKLE_SIZE) const;
        Image TrimRight(int trimColor = PIXEL_WHITE, int spreadRadius = SPREAD_RADIUS, int speckleSize = SPECKLE_SIZE) const;
        Image TrimTop(int trimColor = PIXEL_WHITE, int spreadRadius = SPREAD_RADIUS, int speckleSize = SPECKLE_SIZE) const;
        Image TrimBottom(int trimColor = PIXEL_WHITE, int spreadRadius = SPREAD_RADIUS, int speckleSize = SPECKLE_SIZE) const;
        Image Trim(int trimColor = PIXEL_WHITE, int spreadRadius = SPREAD_RADIUS, int speckleSize = SPECKLE_SIZE) const;

        // Deskew operations
        Image Deskew(float angle, int backgroundColor = PIXEL_WHITE) const;
        Image AutoDeskew(int backgroundColor = PIXEL_WHITE, float minAngle = -5.0f, float maxAngle = 5.0f) const;

        // Feature extraction
        std::vector<float> ToNormalizedArray() const;

        std::vector<Image> Grid(size_t rows, size_t cols) const;
    };

}

#endif // IMAGE_HPP