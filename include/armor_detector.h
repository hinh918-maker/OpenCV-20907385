#ifndef ARMOR_DETECTOR_H
#define ARMOR_DETECTOR_H

#include <opencv2/opencv.hpp>
#include "config.h"

void detectArmor(const cv::Mat& src, cv::Mat& out);

#endif