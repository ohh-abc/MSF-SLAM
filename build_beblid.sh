#!/bin/bash
# BEBLID Descriptor Build and Verification Script
# This script helps compile the project with BEBLID descriptor support

set -e

echo "========================================"
echo "BEBLID Descriptor Build Script"
echo "========================================"

# Check if OpenCV xfeatures2d is installed
echo ""
echo "Checking OpenCV xfeatures2d installation..."

# Try to find xfeatures2d module
if pkg-config --modversion opencv4-xfeatures2d 2>/dev/null; then
    echo "✓ OpenCV xfeatures2d found"
else
    echo "✗ OpenCV xfeatures2d NOT found"
    echo ""
    echo "Install it with:"
    echo "  sudo apt install libopencv-xfeatures2d-dev"
    echo ""
    echo "Or compile from source:"
    echo "  git clone https://github.com/opencv/opencv_contrib.git"
    echo "  cd opencv_contrib"
    echo "  git checkout tags/4.x.x  # use your OpenCV version"
    exit 1
fi

# Check OpenCV version
OPENCV_VERSION=$(pkg-config --modversion opencv4 2>/dev/null || pkg-config --modversion opencv 2>/dev/null || echo "unknown")
echo "OpenCV version: $OPENCV_VERSION"

# Create build directory
BUILD_DIR="./build"
if [ ! -d "$BUILD_DIR" ]; then
    mkdir -p "$BUILD_DIR"
fi

cd "$BUILD_DIR"

echo ""
echo "Running CMake..."
cmake .. -DCMAKE_BUILD_TYPE=Release

echo ""
echo "Building with BEBLID support..."
make -j$(nproc)

echo ""
echo "========================================"
echo "Build completed successfully!"
echo "========================================"
echo ""
echo "BEBLID Configuration:"
echo "  - Descriptor Type: BEBLID (256-bit binary)"
echo "  - Matching Threshold (HIGH): 48"
echo "  - Matching Threshold (LOW): 25"
echo "  - Distance Metric: Hamming"
echo ""
echo "Next steps:"
echo "  1. Run examples from Examples/ directory"
echo "  2. Verify BEBLID is being used by checking output messages"
echo "========================================"
