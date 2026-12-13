#include <opencv2/opencv.hpp>
#include "armor_detector.h"

#include <cmath>
#include <iostream>

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::cerr << "Usage: armor_detect <input-video> <output-video>\n";
        return 1;
    }

    cv::VideoCapture cap(argv[1]);
    if (!cap.isOpened())
    {
        std::cerr << "Error: could not open input video: " << argv[1] << '\n';
        return 1;
    }

    const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0 || !std::isfinite(fps))
    {
        fps = 30.0;
    }

    cv::VideoWriter writer(argv[2],
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps, cv::Size(width, height));
    if (!writer.isOpened())
    {
        std::cerr << "Error: could not open output video: " << argv[2] << '\n';
        return 1;
    }

    cv::Mat frame;
    cv::Mat result;
    std::size_t frameCount = 0;
    while (cap.read(frame))
    {
        detectArmor(frame, result);
        writer.write(result);
        ++frameCount;
    }

    cap.release();
    writer.release();
    if (frameCount == 0)
    {
        std::cerr << "Error: input video contains no readable frames.\n";
        return 1;
    }

    std::cout << "Wrote " << frameCount << " annotated frames to " << argv[2] << '\n';
    return 0;
}