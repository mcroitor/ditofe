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
        /**
         * @brief Loads a PNG or JPEG image from disk and converts to grayscale.
         * Supports RGB and RGBA input; alpha channel is ignored. Throws on failure.
         * @param path The file path to load the image from.
         * @return Loaded Image object.
         */
        static Image Load(const std::string& path);
        /**
         * @brief Saves the image as a PNG file.
         * @param path The file path to save the image.
         */
        void Save(const std::string& path) const;

        // Basic properties
        /**
         * @brief Gets the image width in pixels.
         * @return Image width.
         */
        int GetWidth() const;
        /**
         * @brief Gets the image height in pixels.
         * @return Image height.
         */
        int GetHeight() const;
        /**
         * @brief Gets the pixel value at the specified coordinates.
         * @param x The x-coordinate of the pixel.
         * @param y The y-coordinate of the pixel.
         * @return The pixel value.
         */
        uint8_t GetPixel(int x, int y) const;
        /**
         * @brief Sets the pixel value at the specified coordinates.
         * @param x The x-coordinate of the pixel.
         * @param y The y-coordinate of the pixel.
         * @param color The pixel value to set.
         */
        void SetPixel(int x, int y, uint8_t color);

        // Core transformations
        /**
         * @brief Crops the image to the specified bounding box.
         * @param bbox An array of four integers representing the bounding box [x, y, width, height].
         * @return Cropped image.
         */
        Image Crop(const std::array<int, 4>& bbox) const;
        /**
         * @brief Returns a copy of the image
         * @return Cloned image.
         */
        Image Clone() const;
        /**
         * @brief Converts the image to black and white using the specified threshold.
         * @param threshold The threshold value for conversion.
         * @return Black and white image.
         */
        Image ToBlackWhite(int threshold = PIXEL_GRAY) const;
        /**
         * @brief Spreads the pixels in the image by the specified radius.
         * @param radius The radius for spreading.
         * @return Spread image.
         */
        Image Spread(int radius = 1) const;
        /**
         * @brief Resizes the image to the specified dimensions.
         * @param newWidth The new width of the image.
         * @param newHeight The new height of the image.
         * @return Resized image.
         */
        Image Resize(int newWidth, int newHeight) const;
        /**
         * @brief Removes speckles from the image.
         * @param size The size of the speckles to remove.
         * @return Image with speckles removed.
         */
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