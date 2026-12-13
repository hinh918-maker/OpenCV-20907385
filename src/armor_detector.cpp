#include "armor_detector.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace
{
constexpr double kArmorWidth = 0.135;
constexpr double kArmorHeight = 0.055;
constexpr double kPi = 3.14159265358979323846;

struct LightBar
{
    cv::Point2f center;
    cv::Point2f top;
    cv::Point2f bottom;
    float length;
    float angle;
};

struct BarPair
{
    std::size_t first;
    std::size_t second;
    float score;
};

float angleDifference(float first, float second)
{
    float difference = std::fmod(std::abs(first - second), static_cast<float>(kPi));
    return std::min(difference, static_cast<float>(kPi) - difference);
}

std::vector<LightBar> findLightBars(const cv::Mat& frame)
{
    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

    cv::Mat mask;
    cv::inRange(hsv,
        cv::Scalar(BLUE_H_LOW, BLUE_S_LOW, BLUE_V_LOW),
        cv::Scalar(BLUE_H_HIGH, BLUE_S_HIGH, BLUE_V_HIGH),
        mask);
    const cv::Mat verticalKernel =
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 7));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, verticalKernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<LightBar> bars;
    for (const auto& contour : contours)
    {
        if (contour.size() < 3 || cv::contourArea(contour) < 4.0)
        {
            continue;
        }

        const cv::RotatedRect rect = cv::minAreaRect(contour);
        cv::Point2f box[4];
        rect.points(box);

        float longestEdge = 0.0f;
        cv::Point2f axisStart;
        cv::Point2f axisEnd;
        for (int i = 0; i < 2; ++i)
        {
            const cv::Point2f edgeStart = (box[i] + box[(i + 1) % 4]) * 0.5f;
            const cv::Point2f edgeEnd = (box[(i + 2) % 4] + box[(i + 3) % 4]) * 0.5f;
            const float edgeLength = static_cast<float>(cv::norm(edgeEnd - edgeStart));
            if (edgeLength > longestEdge)
            {
                longestEdge = edgeLength;
                axisStart = edgeStart;
                axisEnd = edgeEnd;
            }
        }

        const float shortEdge = static_cast<float>(cv::norm(box[1] - box[0]));
        const float longEdge = static_cast<float>(cv::norm(box[2] - box[1]));
        const float shortestSide = std::min(shortEdge, longEdge);
        const float longestSide = std::max(shortEdge, longEdge);
        if (longestSide < 8.0f || longestSide > 60.0f ||
            shortestSide < 2.0f || shortestSide > 9.0f ||
            longestSide / shortestSide < 1.8f)
        {
            continue;
        }

        const cv::Point2f direction = axisEnd - axisStart;
        const float angle = std::atan2(direction.y, direction.x);
        const float axisAngle = std::fmod(std::abs(angle), static_cast<float>(kPi));
        const float verticalDeviation =
            std::abs(axisAngle - static_cast<float>(kPi / 2.0));
        if (verticalDeviation > 35.0f * static_cast<float>(kPi) / 180.0f)
        {
            continue;
        }

        if (axisStart.y > axisEnd.y)
        {
            std::swap(axisStart, axisEnd);
        }

        bars.push_back({
            rect.center,
            axisStart,
            axisEnd,
            longestSide,
            angle
        });
    }

    return bars;
}

std::vector<BarPair> pairLightBars(const std::vector<LightBar>& bars)
{
    std::vector<BarPair> pairs;
    for (std::size_t i = 0; i < bars.size(); ++i)
    {
        for (std::size_t j = i + 1; j < bars.size(); ++j)
        {
            const float meanLength = (bars[i].length + bars[j].length) * 0.5f;
            const float horizontalDistance = std::abs(bars[i].center.x - bars[j].center.x);
            const float verticalDistance = std::abs(bars[i].center.y - bars[j].center.y);
            const float lengthRatio = std::max(bars[i].length, bars[j].length) /
                                      std::min(bars[i].length, bars[j].length);
            const float orientationDifference = angleDifference(bars[i].angle, bars[j].angle);
            if (horizontalDistance < meanLength * 1.1f ||
                horizontalDistance > meanLength * 5.5f ||
                verticalDistance > meanLength * 1.6f ||
                lengthRatio > 2.2f || orientationDifference > 0.65f)
            {
                continue;
            }

            const float spacingRatio = horizontalDistance / meanLength;
            const float score = verticalDistance / meanLength +
                                orientationDifference +
                                std::abs(std::log(lengthRatio)) +
                                std::abs(spacingRatio - 2.6f) * 0.25f;
            pairs.push_back({i, j, score});
        }
    }

    std::sort(pairs.begin(), pairs.end(),
        [](const BarPair& first, const BarPair& second) {
            return first.score < second.score;
        });
    return pairs;
}

bool estimateOutwardNormal(const std::vector<cv::Point2f>& imagePoints,
                           const cv::Mat& cameraMatrix,
                           double& angleDegrees,
                           cv::Vec3d& outwardNormal)
{
    const std::vector<cv::Point3f> objectPoints = {
        {-static_cast<float>(kArmorWidth / 2.0), -static_cast<float>(kArmorHeight / 2.0), 0.0f},
        { static_cast<float>(kArmorWidth / 2.0), -static_cast<float>(kArmorHeight / 2.0), 0.0f},
        { static_cast<float>(kArmorWidth / 2.0),  static_cast<float>(kArmorHeight / 2.0), 0.0f},
        {-static_cast<float>(kArmorWidth / 2.0),  static_cast<float>(kArmorHeight / 2.0), 0.0f}
    };

    cv::Mat rotationVector;
    cv::Mat translationVector;
    if (!cv::solvePnP(objectPoints, imagePoints, cameraMatrix, cv::Mat(),
                      rotationVector, translationVector, false, cv::SOLVEPNP_ITERATIVE))
    {
        return false;
    }

    if (translationVector.at<double>(2, 0) <= 0.0)
    {
        return false;
    }

    cv::Mat rotation;
    cv::Rodrigues(rotationVector, rotation);
    outwardNormal = cv::Vec3d(-rotation.at<double>(0, 2),
                              -rotation.at<double>(1, 2),
                              -rotation.at<double>(2, 2));
    const cv::Vec3d toCamera(-translationVector.at<double>(0, 0),
                             -translationVector.at<double>(1, 0),
                             -translationVector.at<double>(2, 0));
    const double cosine = std::max(-1.0, std::min(1.0,
        outwardNormal.dot(toCamera) / cv::norm(outwardNormal) / cv::norm(toCamera)));
    angleDegrees = std::acos(cosine) * 180.0 / kPi;
    return true;
}

void annotateArmor(const std::vector<cv::Point2f>& corners,
                   const cv::Mat& cameraMatrix,
                   cv::Mat& frame)
{
    const cv::Scalar green(40, 235, 40);
    const cv::Scalar yellow(0, 220, 255);
    for (std::size_t i = 0; i < corners.size(); ++i)
    {
        cv::line(frame, corners[i], corners[(i + 1) % corners.size()],
                 green, 2, cv::LINE_AA);
        cv::circle(frame, corners[i], 4, yellow, cv::FILLED, cv::LINE_AA);
    }

    const cv::Rect roi = cv::boundingRect(corners) &
                         cv::Rect(0, 0, frame.cols, frame.rows);
    if (roi.area() > 0)
    {
        cv::rectangle(frame, roi, cv::Scalar(0, 200, 0), 1, cv::LINE_AA);
    }

    double angleDegrees = 180.0;
    cv::Vec3d outwardNormal;
    if (!estimateOutwardNormal(corners, cameraMatrix, angleDegrees, outwardNormal))
    {
        return;
    }

    const cv::Point2f center = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25f;
    if (angleDegrees < 60.0)
    {
        cv::Point2f direction(static_cast<float>(outwardNormal[0]),
                              static_cast<float>(outwardNormal[1]));
        const float projectedLength = static_cast<float>(cv::norm(direction));
        if (projectedLength < 0.08f)
        {
            direction = cv::Point2f(0.0f, -1.0f);
        }
        else
        {
            direction *= 1.0f / projectedLength;
        }

        cv::arrowedLine(frame, center, center + direction * 45.0f,
                        cv::Scalar(0, 80, 255), 2, cv::LINE_AA, 0, 0.25);
    }
}
}

void detectArmor(const cv::Mat& src, cv::Mat& out)
{
    out = src.clone();
    if (src.empty())
    {
        return;
    }

    const double focalLength = static_cast<double>(src.cols);
    const cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) <<
        focalLength, 0.0, (src.cols - 1) * 0.5,
        0.0, focalLength, (src.rows - 1) * 0.5,
        0.0, 0.0, 1.0);

    const std::vector<LightBar> bars = findLightBars(src);
    const std::vector<BarPair> pairs = pairLightBars(bars);
    std::vector<bool> used(bars.size(), false);
    for (const BarPair& pair : pairs)
    {
        if (used[pair.first] || used[pair.second])
        {
            continue;
        }
        used[pair.first] = true;
        used[pair.second] = true;

        const LightBar* left = &bars[pair.first];
        const LightBar* right = &bars[pair.second];
        if (left->center.x > right->center.x)
        {
            std::swap(left, right);
        }

        const std::vector<cv::Point2f> corners = {
            left->top,
            right->top,
            right->bottom,
            left->bottom
        };
        annotateArmor(corners, cameraMatrix, out);
    }
}