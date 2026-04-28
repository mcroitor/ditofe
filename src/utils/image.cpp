#include "image.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__has_include)
#if __has_include(<jpeglib.h>)
#include <jpeglib.h>
#define DITOFE_HAS_JPEG 1
#else
#define DITOFE_HAS_JPEG 0
#endif

#if __has_include(<png.h>)
#include <png.h>
#define DITOFE_HAS_PNG 1
#else
#define DITOFE_HAS_PNG 0
#endif
#else
#define DITOFE_HAS_JPEG 0
#define DITOFE_HAS_PNG 0
#endif

namespace {
    std::string toLowerCopy(std::string value) {
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        return value;
    }

    inline uint8_t rgbToGray(uint8_t r, uint8_t g, uint8_t b) {
        return static_cast<uint8_t>((299 * static_cast<int>(r) + 587 * static_cast<int>(g) + 114 * static_cast<int>(b)) / 1000);
    }
}

namespace Ditofe {

    // ==================== Image ====================

    int Image::GetWidth() const {
        return _width;
    }

    int Image::GetHeight() const {
        return _height;
    }

    uint8_t Image::GetPixel(int x, int y) const {
        if (x < 0 || x >= _width || y < 0 || y >= _height) {
            return PIXEL_WHITE;
        }

        return _data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)];
    }

    void Image::SetPixel(int x, int y, uint8_t color) {
        if (x < 0 || x >= _width || y < 0 || y >= _height) {
            return;
        }

        _data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] = color;
    }

    Image Image::Load(const std::string& path) {
        auto dot = path.find_last_of('.');
        if (dot == std::string::npos) {
            throw std::runtime_error("Image::Load failed: missing file extension: " + path);
        }

        const std::string ext = toLowerCopy(path.substr(dot));

        if (ext == ".jpg" || ext == ".jpeg") {
#if DITOFE_HAS_JPEG
            FILE* file = std::fopen(path.c_str(), "rb");
            if (file == nullptr) {
                throw std::runtime_error("Image::Load failed to open JPEG: " + path);
            }

            jpeg_decompress_struct cinfo;
            jpeg_error_mgr jerr;
            cinfo.err = jpeg_std_error(&jerr);

            jpeg_create_decompress(&cinfo);
            jpeg_stdio_src(&cinfo, file);
            jpeg_read_header(&cinfo, TRUE);
            jpeg_start_decompress(&cinfo);

            Image result;
            result._width = static_cast<int>(cinfo.output_width);
            result._height = static_cast<int>(cinfo.output_height);
            result._data.resize(static_cast<size_t>(result._width) * static_cast<size_t>(result._height));

            const int components = static_cast<int>(cinfo.output_components);
            JSAMPARRAY buffer = (*cinfo.mem->alloc_sarray)(
                reinterpret_cast<j_common_ptr>(&cinfo),
                JPOOL_IMAGE,
                static_cast<JDIMENSION>(result._width * components),
                1
                );

            int y = 0;
            while (cinfo.output_scanline < cinfo.output_height) {
                jpeg_read_scanlines(&cinfo, buffer, 1);
                uint8_t* dstRow = result._data.data() + static_cast<size_t>(y) * static_cast<size_t>(result._width);

                if (components == 1) {
                    std::memcpy(dstRow, buffer[0], static_cast<size_t>(result._width));
                }
                else {
                    for (int x = 0; x < result._width; ++x) {
                        const uint8_t r = buffer[0][x * components + 0];
                        const uint8_t g = buffer[0][x * components + 1];
                        const uint8_t b = buffer[0][x * components + 2];
                        dstRow[x] = rgbToGray(r, g, b);
                    }
                }
                ++y;
            }

            jpeg_finish_decompress(&cinfo);
            jpeg_destroy_decompress(&cinfo);
            std::fclose(file);
            return result;
#else
            throw std::runtime_error("Image::Load JPEG support is unavailable: jpeglib.h not found");
#endif
        }

        if (ext == ".png") {
#if DITOFE_HAS_PNG
            FILE* file = std::fopen(path.c_str(), "rb");
            if (file == nullptr) {
                throw std::runtime_error("Image::Load failed to open PNG: " + path);
            }

            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            if (png == nullptr) {
                std::fclose(file);
                throw std::runtime_error("Image::Load failed to create PNG read struct");
            }

            png_infop info = png_create_info_struct(png);
            if (info == nullptr) {
                png_destroy_read_struct(&png, nullptr, nullptr);
                std::fclose(file);
                throw std::runtime_error("Image::Load failed to create PNG info struct");
            }

            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                throw std::runtime_error("Image::Load failed while decoding PNG: " + path);
            }

            png_init_io(png, file);
            png_read_info(png, info);

            const int width = static_cast<int>(png_get_image_width(png, info));
            const int height = static_cast<int>(png_get_image_height(png, info));
            png_byte colorType = png_get_color_type(png, info);
            png_byte bitDepth = png_get_bit_depth(png, info);

            if (bitDepth == 16) {
                png_set_strip_16(png);
            }
            if (colorType == PNG_COLOR_TYPE_PALETTE) {
                png_set_palette_to_rgb(png);
            }
            if (colorType == PNG_COLOR_TYPE_GRAY && bitDepth < 8) {
                png_set_expand_gray_1_2_4_to_8(png);
            }
            if (png_get_valid(png, info, PNG_INFO_tRNS) != 0) {
                png_set_tRNS_to_alpha(png);
            }
            if (colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_GRAY_ALPHA) {
                png_set_gray_to_rgb(png);
            }
            if (colorType == PNG_COLOR_TYPE_RGB || colorType == PNG_COLOR_TYPE_GRAY_ALPHA || colorType == PNG_COLOR_TYPE_RGB_ALPHA) {
                png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
            }

            png_read_update_info(png, info);

            const int channels = static_cast<int>(png_get_channels(png, info));
            if (channels < 1 || channels > 4) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                throw std::runtime_error("Image::Load PNG decode produced unsupported channel count.");
            }

            const size_t rowBytes = png_get_rowbytes(png, info);
            if (rowBytes < static_cast<size_t>(width) * static_cast<size_t>(channels)) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                throw std::runtime_error("Image::Load PNG decode produced invalid row stride.");
            }

            Image result;
            result._width = width;
            result._height = height;
            result._data.resize(static_cast<size_t>(width) * static_cast<size_t>(height));

            std::vector<uint8_t> pixelBuffer(rowBytes * static_cast<size_t>(height));
            std::vector<png_bytep> rows(static_cast<size_t>(height));
            for (int y = 0; y < height; ++y) {
                rows[static_cast<size_t>(y)] = pixelBuffer.data() + static_cast<size_t>(y) * rowBytes;
            }

            png_read_image(png, rows.data());

            for (int y = 0; y < height; ++y) {
                const uint8_t* srcRow = rows[static_cast<size_t>(y)];
                uint8_t* dstRow = result._data.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
                for (int x = 0; x < width; ++x) {
                    const uint8_t* pixel = srcRow + static_cast<size_t>(x) * static_cast<size_t>(channels);
                    if (channels == 1 || channels == 2) {
                        dstRow[x] = pixel[0];
                    }
                    else {
                        const uint8_t r = pixel[0];
                        const uint8_t g = pixel[1];
                        const uint8_t b = pixel[2];
                        dstRow[x] = rgbToGray(r, g, b);
                    }
                }
            }

            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(file);
            return result;
#else
            throw std::runtime_error("Image::Load PNG support is unavailable: png.h not found");
#endif
        }

        throw std::runtime_error("Image::Load supports only .png/.jpg/.jpeg: " + path);
    }

    void Image::Save(const std::string& path) const {
        if (_width <= 0 || _height <= 0 || _data.empty()) {
            throw std::runtime_error("Image::Save failed: image is empty");
        }

        auto dot = path.find_last_of('.');
        if (dot == std::string::npos) {
            throw std::runtime_error("Image::Save failed: missing file extension: " + path);
        }

        const std::string ext = toLowerCopy(path.substr(dot));

        if (ext == ".png") {
#if DITOFE_HAS_PNG
            FILE* file = std::fopen(path.c_str(), "wb");
            if (file == nullptr) {
                throw std::runtime_error("Image::Save failed to open PNG for writing: " + path);
            }

            png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            if (png == nullptr) {
                std::fclose(file);
                throw std::runtime_error("Image::Save failed to create PNG write struct");
            }

            png_infop info = png_create_info_struct(png);
            if (info == nullptr) {
                png_destroy_write_struct(&png, nullptr);
                std::fclose(file);
                throw std::runtime_error("Image::Save failed to create PNG info struct");
            }

            if (setjmp(png_jmpbuf(png))) {
                png_destroy_write_struct(&png, &info);
                std::fclose(file);
                throw std::runtime_error("Image::Save failed while encoding PNG: " + path);
            }

            png_init_io(png, file);
            png_set_IHDR(
                png,
                info,
                static_cast<png_uint_32>(_width),
                static_cast<png_uint_32>(_height),
                8,
                PNG_COLOR_TYPE_GRAY,
                PNG_INTERLACE_NONE,
                PNG_COMPRESSION_TYPE_DEFAULT,
                PNG_FILTER_TYPE_DEFAULT
            );
            png_write_info(png, info);

            std::vector<png_bytep> rows(static_cast<size_t>(_height));
            for (int y = 0; y < _height; ++y) {
                rows[static_cast<size_t>(y)] = const_cast<png_bytep>(_data.data() + static_cast<size_t>(y) * static_cast<size_t>(_width));
            }

            png_write_image(png, rows.data());
            png_write_end(png, nullptr);
            png_destroy_write_struct(&png, &info);
            std::fclose(file);
            return;
#else
            throw std::runtime_error("Image::Save PNG support is unavailable: png.h not found");
#endif
        }

        if (ext == ".jpg" || ext == ".jpeg") {
#if DITOFE_HAS_JPEG
            FILE* file = std::fopen(path.c_str(), "wb");
            if (file == nullptr) {
                throw std::runtime_error("Image::Save failed to open JPEG for writing: " + path);
            }

            jpeg_compress_struct cinfo;
            jpeg_error_mgr jerr;
            cinfo.err = jpeg_std_error(&jerr);

            jpeg_create_compress(&cinfo);
            jpeg_stdio_dest(&cinfo, file);

            cinfo.image_width = static_cast<JDIMENSION>(_width);
            cinfo.image_height = static_cast<JDIMENSION>(_height);
            cinfo.input_components = 1;
            cinfo.in_color_space = JCS_GRAYSCALE;
            jpeg_set_defaults(&cinfo);
            jpeg_set_quality(&cinfo, 90, TRUE);

            jpeg_start_compress(&cinfo, TRUE);

            while (cinfo.next_scanline < cinfo.image_height) {
                JSAMPROW rowPtr = const_cast<JSAMPROW>(_data.data() + static_cast<size_t>(cinfo.next_scanline) * static_cast<size_t>(_width));
                jpeg_write_scanlines(&cinfo, &rowPtr, 1);
            }

            jpeg_finish_compress(&cinfo);
            jpeg_destroy_compress(&cinfo);
            std::fclose(file);
            return;
#else
            throw std::runtime_error("Image::Save JPEG support is unavailable: jpeglib.h not found");
#endif
        }

        throw std::runtime_error("Image::Save supports only .png/.jpg/.jpeg: " + path);
    }

    int Image::_getLeftMargin(int trimColor) const {
        if (_width <= 0 || _height <= 0 || _data.empty()) {
            return 0;
        }

        for (int x = 0; x < _width; ++x) {
            for (int y = 0; y < _height; ++y) {
                if (_data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] != static_cast<uint8_t>(trimColor)) {
                    return x;
                }
            }
        }

        return _width;
    }
    int Image::_getRightMargin(int trimColor) const {
        if (_width <= 0 || _height <= 0 || _data.empty()) {
            return 0;
        }

        for (int x = _width - 1; x >= 0; --x) {
            for (int y = 0; y < _height; ++y) {
                if (_data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] != static_cast<uint8_t>(trimColor)) {
                    return (_width - 1) - x;
                }
            }
        }

        return _width;
    }
    int Image::_getTopMargin(int trimColor) const {
        if (_width <= 0 || _height <= 0 || _data.empty()) {
            return 0;
        }

        for (int y = 0; y < _height; ++y) {
            for (int x = 0; x < _width; ++x) {
                if (_data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] != static_cast<uint8_t>(trimColor)) {
                    return y;
                }
            }
        }

        return _height;
    }
    int Image::_getBottomMargin(int trimColor) const {
        if (_width <= 0 || _height <= 0 || _data.empty()) {
            return 0;
        }

        for (int y = _height - 1; y >= 0; --y) {
            for (int x = 0; x < _width; ++x) {
                if (_data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] != static_cast<uint8_t>(trimColor)) {
                    return (_height - 1) - y;
                }
            }
        }

        return _height;
    }

    void Image::_create(int width, int height) {
        if (width <= 0 || height <= 0) {
            throw std::runtime_error("Image::_create failed: width and height must be > 0");
        }

        _width = width;
        _height = height;
        _data.assign(static_cast<size_t>(width) * static_cast<size_t>(height), PIXEL_WHITE);
    }

    Image Image::Clone() const {
        Image copy;
        copy._width = _width;
        copy._height = _height;
        copy._data = _data;
        return copy;
    }

    Image Image::Crop(const std::array<int, 4>& bbox) const {
        // bbox = {x, y, width, height}
        int x = std::max(0, bbox[0]);
        int y = std::max(0, bbox[1]);
        int width = std::max(0, bbox[2]);
        int height = std::max(0, bbox[3]);

        if (x >= _width || y >= _height || width <= 0 || height <= 0) {
            throw std::runtime_error("Image::Crop failed: invalid crop rectangle");
        }

        if (x + width > _width) {
            width = _width - x;
        }
        if (y + height > _height) {
            height = _height - y;
        }

        Image cropped;
        cropped._width = width;
        cropped._height = height;
        cropped._data.resize(static_cast<size_t>(width) * static_cast<size_t>(height));

        for (int row = 0; row < height; ++row) {
            const uint8_t* src = _data.data() + static_cast<size_t>(y + row) * static_cast<size_t>(_width) + static_cast<size_t>(x);
            uint8_t* dst = cropped._data.data() + static_cast<size_t>(row) * static_cast<size_t>(width);
            std::memcpy(dst, src, static_cast<size_t>(width));
        }

        return cropped;
    }

    Image Image::Grayscale() const {
        return Clone();
    }

    Image Image::ToBlackWhite(int threshold) const {
        Image bw = Clone();
        for (size_t i = 0; i < bw._data.size(); ++i) {
            bw._data[i] = (bw._data[i] < static_cast<uint8_t>(threshold)) ? PIXEL_BLACK : PIXEL_WHITE;
        }
        return bw;
    }

    Image Image::Spread(int radius) const {
        if (radius <= 0) {
            return Clone();
        }

        Image out = Clone();
        for (int x = 0; x < _width; ++x) {
            for (int y = 0; y < _height; ++y) {
                if (GetPixel(x, y) != PIXEL_BLACK) {
                    continue;
                }

                for (int dx = -radius; dx <= radius; ++dx) {
                    for (int dy = -radius; dy <= radius; ++dy) {
                        const int nx = x + dx;
                        const int ny = y + dy;
                        if (nx >= 0 && nx < _width && ny >= 0 && ny < _height) {
                            out.SetPixel(nx, ny, PIXEL_BLACK);
                        }
                    }
                }
            }
        }

        return out;
    }

    Image Image::Resize(int newWidth, int newHeight) const {
        if (newWidth <= 0 || newHeight <= 0) {
            throw std::runtime_error("Image::Resize failed: dimensions must be > 0");
        }

        Image resized;
        resized._width = newWidth;
        resized._height = newHeight;
        resized._data.resize(static_cast<size_t>(newWidth) * static_cast<size_t>(newHeight));

        const float scaleX = static_cast<float>(_width) / static_cast<float>(newWidth);
        const float scaleY = static_cast<float>(_height) / static_cast<float>(newHeight);

        for (int y = 0; y < newHeight; ++y) {
            for (int x = 0; x < newWidth; ++x) {
                const int srcX = std::min(_width - 1, std::max(0, static_cast<int>(x * scaleX)));
                const int srcY = std::min(_height - 1, std::max(0, static_cast<int>(y * scaleY)));
                resized._data[static_cast<size_t>(y) * static_cast<size_t>(newWidth) + static_cast<size_t>(x)] =
                    _data[static_cast<size_t>(srcY) * static_cast<size_t>(_width) + static_cast<size_t>(srcX)];
            }
        }

        return resized;
    }

    Image Image::RemoveSpeckles(int size) const {
        if (size <= 0) {
            return Clone();
        }

        Image out = Clone();
        for (int x = 0; x < _width; ++x) {
            for (int y = 0; y < _height; ++y) {
                if (out.GetPixel(x, y) != PIXEL_BLACK) {
                    continue;
                }

                bool isSpeckle = true;
                for (int dx = -size; dx <= size; ++dx) {
                    for (int dy = -size; dy <= size; ++dy) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }

                        const int nx = x + dx;
                        const int ny = y + dy;
                        if (nx >= 0 && nx < _width && ny >= 0 && ny < _height) {
                            if (out.GetPixel(nx, ny) == PIXEL_BLACK) {
                                isSpeckle = false;
                                dx = size + 1;
                                break;
                            }
                        }
                    }
                }

                if (isSpeckle) {
                    out.SetPixel(x, y, PIXEL_WHITE);
                }
            }
        }

        return out;
    }

    Image Image::TrimLeft(int trimColor, int spreadRadius, int speckleSize) const {
        Image bw = ToBlackWhite();
        bw = bw.Spread(spreadRadius);
        bw = bw.RemoveSpeckles(speckleSize);

        const int leftMargin = bw._getLeftMargin(trimColor);
        const int croppedWidth = std::max(1, _width - leftMargin);
        return Crop({leftMargin, 0, croppedWidth, _height});
    }

    Image Image::TrimRight(int trimColor, int spreadRadius, int speckleSize) const {
        Image bw = ToBlackWhite();
        bw = bw.Spread(spreadRadius);
        bw = bw.RemoveSpeckles(speckleSize);

        const int rightOffset = bw._getRightMargin(trimColor);
        const int croppedWidth = std::max(1, _width - rightOffset);
        return Crop({0, 0, croppedWidth, _height});
    }

    Image Image::TrimTop(int trimColor, int spreadRadius, int speckleSize) const {
        Image bw = ToBlackWhite();
        bw = bw.Spread(spreadRadius);
        bw = bw.RemoveSpeckles(speckleSize);

        const int topMargin = bw._getTopMargin(trimColor);
        const int croppedHeight = std::max(1, _height - topMargin);
        return Crop({0, topMargin, _width, croppedHeight});
    }

    Image Image::TrimBottom(int trimColor, int spreadRadius, int speckleSize) const {
        Image bw = ToBlackWhite();
        bw = bw.Spread(spreadRadius);
        bw = bw.RemoveSpeckles(speckleSize);

        const int bottomOffset = bw._getBottomMargin(trimColor);
        const int croppedHeight = std::max(1, _height - bottomOffset);
        return Crop({0, 0, _width, croppedHeight});
    }

    Image Image::Trim(int trimColor, int spreadRadius, int speckleSize) const {
        Image bw = ToBlackWhite();
        bw = bw.Spread(spreadRadius);
        bw = bw.RemoveSpeckles(speckleSize);

        const int leftMargin = bw._getLeftMargin(trimColor);
        const int rightOffset = bw._getRightMargin(trimColor);
        const int topMargin = bw._getTopMargin(trimColor);
        const int bottomOffset = bw._getBottomMargin(trimColor);

        const int width = std::max(1, _width - leftMargin - rightOffset);
        const int height = std::max(1, _height - topMargin - bottomOffset);
        return Crop({leftMargin, topMargin, width, height});
    }

    Image Image::_rotateNearestNeighbor(float angle, int backgroundColor) const {
        constexpr float PI = 3.14159265358979323846f;
        const float radians = angle * PI / 180.0f;
        const float c = std::cos(radians);
        const float s = std::sin(radians);

        const float cx = static_cast<float>(_width - 1) * 0.5f;
        const float cy = static_cast<float>(_height - 1) * 0.5f;

        Image rotated = Clone();
        std::fill(rotated._data.begin(), rotated._data.end(), static_cast<uint8_t>(backgroundColor));

        for (int y = 0; y < _height; ++y) {
            for (int x = 0; x < _width; ++x) {
                const float tx = static_cast<float>(x) - cx;
                const float ty = static_cast<float>(y) - cy;

                const float srcXf = c * tx + s * ty + cx;
                const float srcYf = -s * tx + c * ty + cy;

                const int srcX = static_cast<int>(std::round(srcXf));
                const int srcY = static_cast<int>(std::round(srcYf));
                if (srcX >= 0 && srcX < _width && srcY >= 0 && srcY < _height) {
                    rotated._data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] =
                        _data[static_cast<size_t>(srcY) * static_cast<size_t>(_width) + static_cast<size_t>(srcX)];
                }
            }
        }

        return rotated;
    }

    Image Image::Deskew(float angle, int backgroundColor) const {
        return _rotateNearestNeighbor(angle, backgroundColor);
    }

    float Image::_projectionSharpnessScore() const {
        std::vector<int> rowProjection(static_cast<size_t>(_height), 0);
        std::vector<int> colProjection(static_cast<size_t>(_width), 0);

        for (int y = 0; y < _height; ++y) {
            for (int x = 0; x < _width; ++x) {
                if (_data[static_cast<size_t>(y) * static_cast<size_t>(_width) + static_cast<size_t>(x)] == PIXEL_BLACK) {
                    rowProjection[static_cast<size_t>(y)]++;
                    colProjection[static_cast<size_t>(x)]++;
                }
            }
        }

        float score = 0.0f;
        for (int y = 1; y < _height; ++y) {
            score += static_cast<float>(std::abs(rowProjection[static_cast<size_t>(y)] - rowProjection[static_cast<size_t>(y - 1)]));
        }
        for (int x = 1; x < _width; ++x) {
            score += static_cast<float>(std::abs(colProjection[static_cast<size_t>(x)] - colProjection[static_cast<size_t>(x - 1)]));
        }

        return score;
    }

    float Image::_findBestDeskewAngle(float minAngle, float maxAngle, float step, int backgroundColor) const {
        float bestAngle = minAngle;
        float bestScore = -1.0f;

        for (float angle = minAngle; angle <= maxAngle + 1e-6f; angle += step) {
            Image rotated = Deskew(angle, backgroundColor).ToBlackWhite();
            const float score = rotated._projectionSharpnessScore();
            if (score > bestScore) {
                bestScore = score;
                bestAngle = angle;
            }
        }

        return bestAngle;
    }

    Image Image::_prepareForDeskewEstimation() const {
        const int maxSide = 256;
        if (_width <= maxSide && _height <= maxSide) {
            return Grayscale();
        }

        if (_width >= _height) {
            const int newW = maxSide;
            const int newH = std::max(1, static_cast<int>(std::round((static_cast<double>(_height) / static_cast<double>(_width)) * maxSide)));
            return Resize(newW, newH);
        }

        const int newH = maxSide;
        const int newW = std::max(1, static_cast<int>(std::round((static_cast<double>(_width) / static_cast<double>(_height)) * maxSide)));
        return Resize(newW, newH);
    }

    Image Image::AutoDeskew(int backgroundColor, float minAngle, float maxAngle) const {
        if (minAngle > maxAngle) {
            throw std::runtime_error("Image::AutoDeskew failed: minAngle must be <= maxAngle");
        }

        Image estimate = _prepareForDeskewEstimation();
        const float bestCoarse = estimate._findBestDeskewAngle(minAngle, maxAngle, 1.0f, backgroundColor);
        const float fineMin = std::max(minAngle, bestCoarse - 1.0f);
        const float fineMax = std::min(maxAngle, bestCoarse + 1.0f);
        const float bestFine = estimate._findBestDeskewAngle(fineMin, fineMax, 0.2f, backgroundColor);
        return Deskew(bestFine, backgroundColor);
    }

    std::vector<float> Image::ToNormalizedArray() const {
        std::vector<float> out;
        out.reserve(_data.size());
        for (uint8_t v : _data) {
            out.push_back(static_cast<float>(v) / 255.0f);
        }
        return out;
    }

    std::vector<Image> Image::Grid(size_t rows, size_t cols) const {
        if (rows == 0 || cols == 0) {
            throw std::runtime_error("Image::Grid failed: rows and cols must be > 0");
        }
        std::vector<Image> grid;
        grid.reserve(rows * cols);

        const int cellWidth = _width / static_cast<int>(cols);
        const int cellHeight = _height / static_cast<int>(rows);

        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < cols; ++col) {
                const int x = static_cast<int>(col) * cellWidth;
                const int y = static_cast<int>(row) * cellHeight;
                grid.push_back(Crop({x, y, cellWidth, cellHeight}));
            }
        }

        return grid;
    }
}