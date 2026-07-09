#pragma once
// openCV
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>
// PCL
#include <pcl/point_types.h>

/**
 * @struct ImgFeatures
 * @brief Represents image features extracted from a region of interest (ROI).
 *
 * @param is_valid
 * @param normal
 * @param curvature
 * @param centroid_3d null in current frame. In previous frame, there is box centroid projected onto 3D plane.
 * @param centroid_2d In current frame, projected from 3D centroid. In previous frame, projected from 3D centroid, which must be box centroid and has no meaning.
 * @param bbox In current frame, it is the absolute bounding box in image coordinates.
 *             In previous frame, it is the offset within the padded `img_patch` (set by trackImageFeatures),
 *             which includes ZNCC_PAD extra pixels; use img_patch(bbox) to obtain the valid content region.
 * @param points_in_bbox
 * @param img_patch The image region around the feature. Contains ZNCC_PAD extra pixels on each side
 *                  beyond the logical bbox area, providing boundary margin for ZNCC expansion search.
 *                  Set in update_image_features() (previous frame) and setInputImage() (current frame).
 * @param omega_2d [ix^2 ixy; ixy  iy^2] in current frame.
 * @param focusGradScore   image_focus_weight^T * omega_2d * image_focus_weight
 */
struct ImgFeatures
{
    bool is_valid = true;
    Eigen::Vector3f normal;
    float curvature;
    Eigen::Vector3f centroid_3d;
    Eigen::Vector2i centroid_2d;
    cv::Rect bbox;
    std::vector<pcl::PointXYZL> points_in_bbox;
    cv::Mat img_patch;
    Eigen::Matrix2d omega_2d = Eigen::Matrix2d::Identity();
    float focusGradScore = -1.0f;
    // for matching image, use
    // previous_img_features[i].img_patch(this->previous_img_features[i].bbox)  and
    // (*this->current_image)(this->current_img_features[i].bbox)
};

// In this program, template T = uint8_t
template<typename T>
double getSubPixelValue_(const cv::Mat& img, double x, double y)
{
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= img.cols) x = img.cols - 1;
    if (y >= img.rows) y = img.rows - 1;

    int x_lower = int(x);
    int x_upper = x_lower + 1;
    int y_lower = int(y);
    int y_upper = y_lower + 1;

    double xx = x - floor(x);
    double yy = y - floor(y);

    return T((1 - xx) * (1 - yy) * img.ptr<T>(y_lower)[x_lower] + xx * (1 - yy) * img.ptr<T>(y_lower)[x_upper] +
        (1 - xx) * yy * img.ptr<T>(y_upper)[x_lower] + xx * yy * img.ptr<T>(y_upper)[x_upper]);
}// From COIN_LIO_COMMON_LIB_H_
