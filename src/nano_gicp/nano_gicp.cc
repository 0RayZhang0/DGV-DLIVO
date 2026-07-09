/***********************************************************
 *                                                         *
 * Copyright (c)                                           *
 *                                                         *
 * The Verifiable & Control-Theoretic Robotics (VECTR) Lab *
 * University of California, Los Angeles                   *
 *                                                         *
 * Authors: Kenny J. Chen, Ryan Nemiroff, Brett T. Lopez   *
 * Contact: {kennyjchen, ryguyn, btlopez}@ucla.edu         *
 *                                                         *
 ***********************************************************/

/***********************************************************************
 * BSD 3-Clause License
 *
 * Copyright (c) 2020, SMRT-AIST
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived from
 *    this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *************************************************************************/

#include "dlio/dlio.h"
#include "nano_gicp/nano_gicp.h"

template class nano_gicp::NanoGICP<PointType, PointType>;

namespace nano_gicp {

constexpr bool VISUAL_DEBUG_PRINT = false;

template <typename PointSource, typename PointTarget>
NanoGICP<PointSource, PointTarget>::NanoGICP() {
#ifdef _OPENMP
  num_threads_ = omp_get_max_threads();
#else
  num_threads_ = 1;
#endif

  k_correspondences_ = 20;
  reg_name_ = "NanoGICP";
  corr_dist_threshold_ = std::numeric_limits<float>::max();

  regularization_method_ = RegularizationMethod::PLANE;
}

template <typename PointSource, typename PointTarget>
NanoGICP<PointSource, PointTarget>::~NanoGICP() {}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setNumThreads(int n) {
  num_threads_ = n;

#ifdef _OPENMP
  if (n == 0) {
    num_threads_ = omp_get_max_threads();
  }
#endif
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setCorrespondenceRandomness(int k) {
  k_correspondences_ = k;
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setMaxCorrespondenceDistance(double corr) {
  corr_dist_threshold_ = corr;
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setRegularizationMethod(RegularizationMethod method) {
  regularization_method_ = method;
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::swapSourceAndTarget() {
  input_.swap(target_);
  source_kdtree_.swap(target_kdtree_);
  source_covs_.swap(target_covs_);

  correspondences_.clear();
  sq_distances_.clear();
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::clearSource() {
  input_.reset();
  source_covs_.reset();
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::clearTarget() {
  target_.reset();
  target_covs_.reset();
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::registerInputSource(const PointCloudSourceConstPtr& cloud) {
  if (input_ == cloud) {
    return;
  }
  pcl::Registration<PointSource, PointTarget, Scalar>::setInputSource(cloud);
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::registerInputTarget(const PointCloudTargetConstPtr& cloud) {
  if (target_ == cloud) {
    return;
  }
  pcl::Registration<PointSource, PointTarget, Scalar>::setInputTarget(cloud);
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setInputSource(const PointCloudSourceConstPtr& cloud) {
  if (input_ == cloud) {
    return;
  }

  pcl::Registration<PointSource, PointTarget, Scalar>::setInputSource(cloud);

  std::shared_ptr<nanoflann::KdTreeFLANN<PointSource>> source_kdtree = std::make_shared<nanoflann::KdTreeFLANN<PointSource>>();
  source_kdtree->setInputCloud(cloud);
  source_kdtree_ = source_kdtree;

  source_covs_.reset();
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setInputTarget(const PointCloudTargetConstPtr& cloud) {
  if (target_ == cloud) {
    return;
  }
  pcl::Registration<PointSource, PointTarget, Scalar>::setInputTarget(cloud);

  std::shared_ptr<nanoflann::KdTreeFLANN<PointTarget>> target_kdtree = std::make_shared<nanoflann::KdTreeFLANN<PointTarget>>();
  target_kdtree->setInputCloud(cloud);
  target_kdtree_ = target_kdtree;

  target_covs_.reset();
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setSourceCovariances(const std::shared_ptr<const CovarianceList>& covs) {
  source_covs_ = covs;
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setTargetCovariances(const std::shared_ptr<const CovarianceList>& covs) {
  target_covs_ = covs;
}

template <typename PointSource, typename PointTarget>
bool NanoGICP<PointSource, PointTarget>::calculateSourceCovariances() {
  std::shared_ptr<CovarianceList> source_covs = std::make_shared<CovarianceList>();
  std::shared_ptr<float> source_density = std::make_shared<float>();
  bool ret = calculate_covariances(input_, *source_kdtree_, *source_covs, *source_density);
  source_covs_ = source_covs;
  source_density_ = *source_density;
  return ret;
}

template <typename PointSource, typename PointTarget>
bool NanoGICP<PointSource, PointTarget>::calculateTargetCovariances() {
  std::shared_ptr<CovarianceList> target_covs = std::make_shared<CovarianceList>();
  std::shared_ptr<float> target_density = std::make_shared<float>();
  bool ret = calculate_covariances(target_, *target_kdtree_, *target_covs, *target_density);
  target_covs_ = target_covs;
  target_density_ = *target_density;
  return ret;
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::computeTransformation(PointCloudSource& output, const Matrix4& guess) {
  if (source_covs_ == nullptr || source_covs_->size() != input_->size()) {
    calculateSourceCovariances();
  }
  if (target_covs_ == nullptr || target_covs_->size() != target_->size()) {
    calculateTargetCovariances();
  }

  LsqRegistration<PointSource, PointTarget>::computeTransformation(output, guess);
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::update_correspondences(const Eigen::Isometry3d& trans) {
  assert(source_covs_ != nullptr && source_covs_->size() == input_->size());
  assert(target_covs_ != nullptr && target_covs_->size() == target_->size());

  Eigen::Isometry3f trans_f = trans.cast<float>();

  correspondences_.resize(input_->size());
  sq_distances_.resize(input_->size());
  mahalanobis_.resize(input_->size());

  std::vector<int> k_indices(1);
  std::vector<float> k_sq_dists(1);

#pragma omp parallel for num_threads(num_threads_) firstprivate(k_indices, k_sq_dists) schedule(guided, 8)
  for (int i = 0; i < input_->size(); i++) {
    PointTarget pt;
    pt.getVector4fMap() = trans_f * input_->at(i).getVector4fMap();

    target_kdtree_->nearestKSearch(pt, 1, k_indices, k_sq_dists);

    sq_distances_[i] = k_sq_dists[0];
    correspondences_[i] = k_sq_dists[0] < corr_dist_threshold_ * corr_dist_threshold_ ? k_indices[0] : -1;

    if (correspondences_[i] < 0) {
      continue;
    }

    const int target_index = correspondences_[i];
    const auto& cov_A = (*source_covs_)[i];
    const auto& cov_B = (*target_covs_)[target_index];

    Eigen::Matrix4d RCR = cov_B + trans.matrix() * cov_A * trans.matrix().transpose();
    RCR(3, 3) = 1.0;

    mahalanobis_[i] = RCR.inverse();
    mahalanobis_[i](3, 3) = 0.0f;
  }

  num_correspondences = std::count_if(correspondences_.begin(), correspondences_.end(), [](int c){return c > 0;});
}

template <typename PointSource, typename PointTarget>
double NanoGICP<PointSource, PointTarget>::linearize(const Eigen::Isometry3d& trans, Eigen::Matrix<double, 6, 6>* H, Eigen::Matrix<double, 6, 1>* b) {
  update_correspondences(trans);

  this->zncc_shift_uv_.assign(this->previous_img_features.size(), Eigen::Vector2d::Zero());
  this->visual_match_uv_.assign(this->previous_img_features.size(), Eigen::Vector2d::Zero());
  this->visual_match_info_.assign(this->previous_img_features.size(), Eigen::Matrix3d::Zero());
  this->visual_match_valid_.assign(this->previous_img_features.size(), 0);
  this->visual_error_enabled_ = false;

  double sum_errors = 0.0;
  std::vector<Eigen::Matrix<double, 6, 6>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6>>> Hs(num_threads_);
  std::vector<Eigen::Matrix<double, 6, 1>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 1>>> bs(num_threads_);
  for (int i = 0; i < num_threads_; i++) {
    Hs[i].setZero();
    bs[i].setZero();
  }

#pragma omp parallel for num_threads(num_threads_) reduction(+ : sum_errors) schedule(guided, 8)
  for (int i = 0; i < input_->size(); i++) {
    int target_index = correspondences_[i];
    if (target_index < 0) {
      continue;
    }

    const Eigen::Vector4d mean_A = input_->at(i).getVector4fMap().template cast<double>();

    const Eigen::Vector4d mean_B = target_->at(target_index).getVector4fMap().template cast<double>();

    const Eigen::Vector4d transed_mean_A = trans * mean_A;
    const Eigen::Vector4d error = mean_B - transed_mean_A;

    sum_errors += error.transpose() * mahalanobis_[i] * error;

    if (H == nullptr || b == nullptr) {
      continue;
    }

    Eigen::Matrix<double, 4, 6> dtdx0 = Eigen::Matrix<double, 4, 6>::Zero();
    dtdx0.block<3, 3>(0, 0) = skewd(transed_mean_A.head<3>());
    dtdx0.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();

    Eigen::Matrix<double, 4, 6> jlossexp = dtdx0;

    Eigen::Matrix<double, 6, 6> Hi = jlossexp.transpose() * mahalanobis_[i] * jlossexp;
    Eigen::Matrix<double, 6, 1> bi = jlossexp.transpose() * mahalanobis_[i] * error;

    Hs[omp_get_thread_num()] += Hi;
    bs[omp_get_thread_num()] += bi;
  }

  if (H && b) {
    H->setZero();
    b->setZero();
    for (int i = 0; i < num_threads_; i++) {
      (*H) += Hs[i];
      (*b) += bs[i];
    }
  }

    if (first_linearize_)
      {this->detectDegeneration(*H);}

    bool full_attention_mode = this->full_attention_mode_;
    if (this->degeneration_state_ != DegenerationState::NONE)
    {
      Eigen::Isometry3d trans_World2Cam = (trans * this->camera_pose.cast<double>()).inverse();

      Eigen::Matrix<double, 6, 6> debug_H = Eigen::Matrix<double, 6, 6>::Zero();
      Eigen::Matrix<double, 6, 1> debug_b = Eigen::Matrix<double, 6, 1>::Zero();
      double debug_error = 0.0;
      for (int i = 0; i < this->previous_img_features.size(); ++i)
      {
        if (this->previous_img_features[i].is_valid == false || this->current_img_features[i].is_valid == false) continue;
        {
          const int pad_x = this->previous_img_features[i].bbox.x;
          const int pad_y = this->previous_img_features[i].bbox.y;
          const cv::Mat prev_patch = this->previous_img_features[i].img_patch(this->previous_img_features[i].bbox);
          const cv::Mat &curr_patch = this->current_img_features[i].img_patch;
          if (curr_patch.rows > prev_patch.rows && curr_patch.cols > prev_patch.cols)
        {
          Eigen::Vector3d P_world = this->previous_img_features[i].centroid_3d.cast<double>();
          // P_cam_opt = (trans * camera_pose)^{-1}  * P_world
          Eigen::Vector3d P_cam_opt = trans_World2Cam * P_world;

          double base_du = 0.0;
          double base_dv = 0.0;
          double Z = P_cam_opt.z();
          if (Z > 0){
            double u_opt = this->camera_fx_ * (P_cam_opt.x() / Z) + this->camera_cx_;
            double v_opt = this->camera_fy_ * (P_cam_opt.y() / Z) + this->camera_cy_;

            base_du = u_opt - static_cast<double>(this->current_img_features[i].centroid_2d.x());
            base_dv = v_opt - static_cast<double>(this->current_img_features[i].centroid_2d.y());
          }else{ROS_ERROR_STREAM("Invalid depth value in ZNCC, which should not happen");}

          // ZNCC block matching.
          double best_zncc = -1.0;
          double best_du = base_du;
          double best_dv = base_dv;

          const int coarse_radius = 5;
          const double coarse_step = 1.0;
          const int extra_steps = 7;
          const double fine_radius = 1.0;
          const double fine_step = 0.25;

          // Exclude the padded boundary reserved during feature extraction.
          int start_u = coarse_radius;
          int end_u = prev_patch.rows - coarse_radius;
          int start_v = coarse_radius;
          int end_v = prev_patch.cols - coarse_radius;

          // Precompute static statistics for the reference patch.
          double mean_prev = 0.0, var_prev = 0.0;
          int count_prev = 0;
          double sum_prev = 0.0, sum_sq_prev = 0.0;
          const int npix = (end_u - start_u) * (end_v - start_v);
          if (npix <= 0) { continue; }
          std::vector<uint8_t> prev_vals(npix);
          int idx = 0;
          for (int u = start_u; u < end_u; ++u){
            for (int v = start_v; v < end_v; ++v){
              uint8_t p = prev_patch.ptr<uint8_t>(u)[v];
              sum_prev += p;
              sum_sq_prev += p * p;
              prev_vals[idx++] = p;
              count_prev++;
            }
          }
          if (count_prev > 0) {
            mean_prev = sum_prev / count_prev;
            var_prev = sum_sq_prev / count_prev - mean_prev * mean_prev;
          }

    const auto evaluate_shift = [&](double test_du, double test_dv, double &zncc_out) -> bool
          {
            if (count_prev == 0) return false;

            double sum_curr = 0.0, sum_sq_curr = 0.0, sum_cross = 0.0;
            int idx = 0;
            for (int u = start_u; u < end_u; ++u){
              for (int v = start_v; v < end_v; ++v){
                double p_curr = getSubPixelValue_<uint8_t>(curr_patch, pad_x + static_cast<double>(v) + test_du, pad_y + static_cast<double>(u) + test_dv);
                double p_prev = prev_vals[idx++];
                sum_curr += p_curr;
                sum_sq_curr += p_curr * p_curr;
                sum_cross += p_prev * p_curr;
              }
            }

            double mean_curr = sum_curr / count_prev;
            double var_curr = sum_sq_curr / count_prev - mean_curr * mean_curr;
            double covar = sum_cross / count_prev - mean_prev * mean_curr;

            if (var_prev <= 0.0 || var_curr <= 0.0) return false;

            zncc_out = covar / std::sqrt(var_prev * var_curr);
            return true;
          };

          const int coarse_steps = static_cast<int>((2.0 * coarse_radius) / coarse_step) + 1;
          std::vector<double> coarse_best_zncc_rows(coarse_steps, -1.0);
          std::vector<double> coarse_best_du_rows(coarse_steps, base_du);
          std::vector<double> coarse_best_dv_rows(coarse_steps, base_dv);

#pragma omp parallel for num_threads(num_threads_) schedule(dynamic,1) if(count_prev > 800)
          for (int du_idx = 0; du_idx < coarse_steps; ++du_idx)
          {
            const double ddu = -coarse_radius + du_idx * coarse_step;
            double local_best_zncc = -1.0;
            double local_best_du = base_du + ddu;
            double local_best_dv = base_dv;

            for (int dv_idx = 0; dv_idx < coarse_steps; ++dv_idx)
            {
              const double ddv = -coarse_radius + dv_idx * coarse_step;
              const double test_du = base_du + ddu;
              const double test_dv = base_dv + ddv;

              double zncc = -1.0;
              if (!evaluate_shift(test_du, test_dv, zncc)) {continue;}

              if (zncc > local_best_zncc)
              {
                local_best_zncc = zncc;
                local_best_du = test_du;
                local_best_dv = test_dv;
              }
            }

            coarse_best_zncc_rows[du_idx] = local_best_zncc;
            coarse_best_du_rows[du_idx] = local_best_du;
            coarse_best_dv_rows[du_idx] = local_best_dv;
          }

          double coarse_best_zncc = -1.0;
          double coarse_best_du = base_du;
          double coarse_best_dv = base_dv;
          for (int du_idx = 0; du_idx < coarse_steps; ++du_idx)
          {
            if (coarse_best_zncc_rows[du_idx] > coarse_best_zncc)
            {
              coarse_best_zncc = coarse_best_zncc_rows[du_idx];
              coarse_best_du = coarse_best_du_rows[du_idx];
              coarse_best_dv = coarse_best_dv_rows[du_idx];
            }
          }

          // Expand the search window when the coarse match reaches the boundary.
          int expand_du_dir = 0;
          if (coarse_best_du > base_du + coarse_radius - coarse_step) expand_du_dir = 1;
          else if (coarse_best_du < base_du - coarse_radius + coarse_step) expand_du_dir = -1;

          int expand_dv_dir = 0;
          if (coarse_best_dv > base_dv + coarse_radius - coarse_step) expand_dv_dir = 1;
          else if (coarse_best_dv < base_dv - coarse_radius + coarse_step) expand_dv_dir = -1;

          if (expand_du_dir != 0 || expand_dv_dir != 0) {
            std::vector<double> ext_du_list;
            std::vector<double> ext_dv_list;
            ext_du_list.reserve(extra_steps * coarse_steps * 2 + extra_steps * extra_steps);
            ext_dv_list.reserve(extra_steps * coarse_steps * 2 + extra_steps * extra_steps);

            if (expand_du_dir != 0) {
              for (int i = 1; i <= extra_steps; ++i) {
                double edu = coarse_best_du + expand_du_dir * i * coarse_step;
                for (int dv_idx = 0; dv_idx < coarse_steps; ++dv_idx) {
                  ext_du_list.push_back(edu);
                  ext_dv_list.push_back(base_dv - coarse_radius + dv_idx * coarse_step);
                }
                if (expand_dv_dir != 0) {
                  for (int j = 1; j <= extra_steps; ++j) {
                    ext_du_list.push_back(edu);
                    ext_dv_list.push_back(coarse_best_dv + expand_dv_dir * j * coarse_step);
                  }
                }
              }
            }
            if (expand_dv_dir != 0) {
              for (int j = 1; j <= extra_steps; ++j) {
                double edv = coarse_best_dv + expand_dv_dir * j * coarse_step;
                for (int du_idx = 0; du_idx < coarse_steps; ++du_idx) {
                  ext_du_list.push_back(base_du - coarse_radius + du_idx * coarse_step);
                  ext_dv_list.push_back(edv);
                }
              }
            }

            int num_ext = ext_du_list.size();
            std::vector<double> ext_best_zncc(num_ext, -1.0);

#pragma omp parallel for num_threads(num_threads_) schedule(dynamic,1) if(count_prev > 800)
            for (int k = 0; k < num_ext; ++k)
            {
               double zncc = -1.0;
               if (evaluate_shift(ext_du_list[k], ext_dv_list[k], zncc)) {
                 ext_best_zncc[k] = zncc;
               }
            }

            for (int k = 0; k < num_ext; ++k) {
               if (ext_best_zncc[k] > coarse_best_zncc) {
                 coarse_best_zncc = ext_best_zncc[k];
                 coarse_best_du = ext_du_list[k];
                 coarse_best_dv = ext_dv_list[k];
               }
            }
          }

          const int fine_steps = static_cast<int>((2.0 * fine_radius) / fine_step) + 1;
          std::vector<double> fine_best_zncc_rows(fine_steps, -1.0);
          std::vector<double> fine_best_du_rows(fine_steps, coarse_best_du);
          std::vector<double> fine_best_dv_rows(fine_steps, coarse_best_dv);

#pragma omp parallel for num_threads(num_threads_) schedule(dynamic,1) if(count_prev > 800)
          for (int du_idx = 0; du_idx < fine_steps; ++du_idx)
          {
            const double ddu = -fine_radius + du_idx * fine_step;
            double local_best_zncc = -1.0;
            double local_best_du = coarse_best_du + ddu;
            double local_best_dv = coarse_best_dv;

            for (int dv_idx = 0; dv_idx < fine_steps; ++dv_idx)
            {
              const double ddv = -fine_radius + dv_idx * fine_step;
              const double test_du = coarse_best_du + ddu;
              const double test_dv = coarse_best_dv + ddv;

              double zncc = -1.0;
              if (!evaluate_shift(test_du, test_dv, zncc)){continue;}

              if (zncc > local_best_zncc)
              {
                local_best_zncc = zncc;
                local_best_du = test_du;
                local_best_dv = test_dv;
              }
            }

            fine_best_zncc_rows[du_idx] = local_best_zncc;
            fine_best_du_rows[du_idx] = local_best_du;
            fine_best_dv_rows[du_idx] = local_best_dv;
          }

          best_zncc = coarse_best_zncc;
          best_du = coarse_best_du;
          best_dv = coarse_best_dv;
          for (int du_idx = 0; du_idx < fine_steps; ++du_idx)
          {
            if (fine_best_zncc_rows[du_idx] > best_zncc)
            {
              best_zncc = fine_best_zncc_rows[du_idx];
              best_du = fine_best_du_rows[du_idx];
              best_dv = fine_best_dv_rows[du_idx];
            }
          }

          const bool hit_edge = (std::abs(coarse_best_du - base_du) > coarse_radius + extra_steps - coarse_step) ||
                                (std::abs(coarse_best_dv - base_dv) > coarse_radius + extra_steps - coarse_step);
          if (hit_edge) {
            ROS_WARN_STREAM("Hit second ZNCC outlier, may need a bigger search radius. Final steps: "<< (best_du - base_du) << ", " << (best_dv - base_dv));}

          // Store the ZNCC displacement for visualization and sanity checking.
          if(this->first_linearize_){
              this->zncc_shift_uv_[i] = Eigen::Vector2d(best_du,best_dv);}

          // Cross-dimensional visual information fusion and Jacobian computation.
          if (Z > 0 && best_zncc > 0.85)
          {
            Eigen::Matrix3d R_World2Cam = trans_World2Cam.linear();
            Eigen::Matrix3d R_Cam2World = R_World2Cam.transpose();
            double e_u = base_du - best_du;
            double e_v = base_dv - best_dv;

            Eigen::Vector3d e_3D(e_u * Z / this->camera_fx_, e_v * Z / this->camera_fy_, 0.0);
            Eigen::Vector3d e_3D_world = R_Cam2World * e_3D;

            Eigen::Matrix<double, 2, 3> J_cam;
            J_cam << this->camera_fx_ / Z, 0.0, -this->camera_fx_ * P_cam_opt.x() / (Z * Z),
                0.0, this->camera_fy_ / Z, -this->camera_fy_ * P_cam_opt.y() / (Z * Z);

            Eigen::Matrix3d Omega_3D = Eigen::Matrix3d::Zero();
            if (!full_attention_mode){
              Eigen::Vector3d d_need_world = this->d_need_world_;
              Eigen::Vector3d d_need_cam = R_World2Cam * d_need_world;
              Eigen::Vector2d v_2D = J_cam * d_need_cam;
              double w_fusion = v_2D.transpose() * this->current_img_features[i].omega_2d * v_2D;
              Omega_3D = w_fusion * (d_need_world * d_need_world.transpose());
            }
            else{
              Eigen::Vector3d n_world = this->previous_img_features[i].normal.cast<double>().normalized();
              // Build the tangent-plane projection matrix: I - n * n^T.
              Eigen::Matrix3d P_tangent = Eigen::Matrix3d::Identity() - n_world * n_world.transpose();
              Eigen::Matrix<double, 2, 3> J_world = J_cam * R_World2Cam;
              Eigen::Matrix3d Omega_3D_raw = J_world.transpose() * this->current_img_features[i].omega_2d * J_world;

              // Constrain the 3D visual information matrix to the point-cloud tangent plane.
              // (J_world * P_tangent)^T * omega_2d * (J_world * P_tangent)
              Omega_3D = P_tangent * Omega_3D_raw * P_tangent;

              // Add a small normal-direction epsilon to avoid numerical issues when Omega_3D is near zero.
              Omega_3D += 1e-6 * (n_world * n_world.transpose());
            }

            Eigen::Vector3d transed_mean_A = trans * P_world;

            Eigen::Matrix<double, 3, 6> J_point_world = Eigen::Matrix<double, 3, 6>::Zero();
            J_point_world.block<3, 3>(0, 0) = skewd(transed_mean_A);
            J_point_world.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();

            Eigen::Matrix<double, 3, 6> J_masked_vision = J_point_world;

            if (this->degeneration_state_ == DegenerationState::TRANSLATION_DEGENERATED)
            {
              // J_masked_vision = [0  I])
              J_masked_vision.block<3, 3>(0, 0).setZero();
            }
            else if (this->degeneration_state_ == DegenerationState::ROTATION_DEGENERATED)
            {
              // J_masked_vision = [-[P_c]x  0])
              J_masked_vision.block<3, 3>(0, 3).setZero();
            }
            else if (this->degeneration_state_ == DegenerationState::ALL_DEGENERATED)
            {
              // All components are degenerate; the separated handling path is not implemented yet,
              // so keep the full J_space structure for now.
            }

            this->visual_match_uv_[i] = Eigen::Vector2d(best_du, best_dv);
            this->visual_match_info_[i] = Omega_3D;
            this->visual_match_valid_[i] = 1;

            Eigen::Matrix<double, 6, 6> H_vis = J_masked_vision.transpose() * Omega_3D * J_masked_vision;
            Eigen::Matrix<double, 6, 1> b_vis = J_masked_vision.transpose() * Omega_3D * e_3D_world;
            debug_H += H_vis;
            debug_b += b_vis;
            debug_error += e_3D_world.transpose() * Omega_3D * e_3D_world;
          }
        }
        else
        {
          ROS_WARN_STREAM("img patch size mismatch, which should not happen!");
        }
        }
      }

      double trace_visual = debug_H.trace();
      if(trace_visual < 1e-2){
        ROS_ERROR("Not enough visual information in degeneration direction, skip visual information fusion for this iteration.");
        return sum_errors;
      }
      this->visual_error_enabled_ = true;

      if (first_linearize_) {
        constexpr double kMaxVisScale = 1.5;
        this->vis_scale_ = std::min(this->expected_visual_eig_ / trace_visual, kMaxVisScale);
        first_linearize_ = false;
      }

      // Mask LiDAR information along the degenerate direction before adding visual constraints.
      Eigen::Matrix3d P_degen_ ;
      if(!this->full_attention_mode_){
        P_degen_ = Eigen::Matrix3d::Identity() - this->d_need_world_ * this->d_need_world_.transpose();
      }else{
        P_degen_ = this->d_eigMax_world_ * this->d_eigMax_world_.transpose();
      }

      Eigen::Matrix<double, 6, 6> T_mask_lidar_ = Eigen::Matrix<double, 6, 6>::Identity();
      if(this->degeneration_state_ == DegenerationState::TRANSLATION_DEGENERATED){
        // T_mask_lidar_ = [I  0      ]        H = [H_rr            H_rt * P]   b = [b_r]
        //                 [0  P_degen]            [P * H_tr    P * H_tt * P]        P * b_t]
        T_mask_lidar_.block<3, 3>(3, 3) = P_degen_;
        (*H) = T_mask_lidar_ * (*H)* T_mask_lidar_;
        (*b) = T_mask_lidar_ * (*b);
      }else if(this->degeneration_state_ == DegenerationState::ROTATION_DEGENERATED){
        T_mask_lidar_.block<3, 3>(0, 0) = P_degen_;
        (*H) = T_mask_lidar_ * (*H)* T_mask_lidar_;
        (*b) = T_mask_lidar_ * (*b);
      }else if(this->degeneration_state_ == DegenerationState::ALL_DEGENERATED){
        // All components are degenerate; the separated handling path is not implemented yet,
        // so keep the full T_mask_lidar_ structure for now.
      }

      if (VISUAL_DEBUG_PRINT) {
        std::cout << "Current vis_scale_: " << vis_scale_ << std::endl;
        std::cout << "d_need_: " << d_need_world_.transpose() << std::endl;
        std::cout << "Total Visual debug_H:\n"<< debug_H.block<3,3>(3,3) << std::endl;
        std::cout << "Total Visual debug_b:\n"<< debug_b.transpose() << std::endl;
        std::cout << "Total Visual debug_error: " << debug_error << std::endl;
      }

      if (H && b)
      {
        debug_H *= vis_scale_;
        debug_b *= vis_scale_;
        debug_error *= vis_scale_;

        (*H) += debug_H;
        (*b) += debug_b;
        sum_errors += debug_error;
      }

      if (VISUAL_DEBUG_PRINT) {
        std::cout << "Total Lidar + Visual H:\n"<< *H << std::endl;
        std::cout << "Total Lidar + Visual b:\n"<< (*b).transpose() << std::endl;
        std::cout << "Total Lidar + Visual error: " << sum_errors << std::endl;
      }
    }

  return sum_errors;
}

template <typename PointSource, typename PointTarget>
double NanoGICP<PointSource, PointTarget>::compute_error(const Eigen::Isometry3d& trans) {
  double sum_errors = 0.0;

#pragma omp parallel for num_threads(num_threads_) reduction(+ : sum_errors) schedule(guided, 8)
  for (int i = 0; i < input_->size(); i++) {
    int target_index = correspondences_[i];
    if (target_index < 0) {
      continue;
    }

    const Eigen::Vector4d mean_A = input_->at(i).getVector4fMap().template cast<double>();

    const Eigen::Vector4d mean_B = target_->at(target_index).getVector4fMap().template cast<double>();

    const Eigen::Vector4d transed_mean_A = trans * mean_A;
    const Eigen::Vector4d error = mean_B - transed_mean_A;

    sum_errors += error.transpose() * mahalanobis_[i] * error;
  }

  // Visual error.
  if (this->visual_error_enabled_) {
    Eigen::Isometry3d trans_World2Cam = (trans * this->camera_pose.cast<double>()).inverse();
    double visual_error = 0.0;

    for (int i = 0; i < this->previous_img_features.size(); ++i) {
      if (i >= this->current_img_features.size() || i >= this->visual_match_valid_.size()) {
        break;
      }
      if (!this->visual_match_valid_[i]) {
        continue;
      }

      Eigen::Vector3d P_world = this->previous_img_features[i].centroid_3d.cast<double>();
      Eigen::Vector3d P_cam_opt = trans_World2Cam * P_world;
      double Z = P_cam_opt.z();
      if (Z <= 0.0) continue;

      double u_opt = this->camera_fx_ * (P_cam_opt.x() / Z) + this->camera_cx_;
      double v_opt = this->camera_fy_ * (P_cam_opt.y() / Z) + this->camera_cy_;
      double base_du = u_opt - static_cast<double>(this->current_img_features[i].centroid_2d.x());
      double base_dv = v_opt - static_cast<double>(this->current_img_features[i].centroid_2d.y());

      double e_u = base_du - this->visual_match_uv_[i].x();
      double e_v = base_dv - this->visual_match_uv_[i].y();
      Eigen::Vector3d e_3D(e_u * Z / this->camera_fx_, e_v * Z / this->camera_fy_, 0.0);
      Eigen::Vector3d e_3D_world = trans_World2Cam.linear().transpose() * e_3D;

      visual_error += e_3D_world.transpose() * this->visual_match_info_[i] * e_3D_world;
    }

    sum_errors += this->vis_scale_ * visual_error;
  }

  return sum_errors;
}

template <typename PointSource, typename PointTarget>
template <typename PointT>
bool NanoGICP<PointSource, PointTarget>::calculate_covariances(
  const typename pcl::PointCloud<PointT>::ConstPtr& cloud,
  const nanoflann::KdTreeFLANN<PointT>& kdtree,
  CovarianceList& covariances,
  float& density) {

  covariances.resize(cloud->size());
  float sum_k_sq_distances = 0.0;

#pragma omp parallel for num_threads(num_threads_) schedule(guided, 8) reduction(+:sum_k_sq_distances)
  for (int i = 0; i < cloud->size(); i++) {
    std::vector<int> k_indices;
    std::vector<float> k_sq_distances;
    kdtree.nearestKSearch(cloud->at(i), k_correspondences_, k_indices, k_sq_distances);

    const int normalization = ((k_correspondences_ - 1) * (2 + k_correspondences_)) / 2;
    sum_k_sq_distances += std::accumulate(k_sq_distances.begin()+1, k_sq_distances.end(), 0.0) / normalization;

    Eigen::Matrix<double, 4, -1> neighbors(4, k_correspondences_);
    for (int j = 0; j < k_indices.size(); j++) {
      neighbors.col(j) = cloud->at(k_indices[j]).getVector4fMap().template cast<double>();
    }

    neighbors.colwise() -= neighbors.rowwise().mean().eval();
    Eigen::Matrix4d cov = neighbors * neighbors.transpose() / k_correspondences_;

    if (regularization_method_ == RegularizationMethod::NONE) {
      covariances[i] = cov;
    } else if (regularization_method_ == RegularizationMethod::FROBENIUS) {
      double lambda = 1e-3;
      Eigen::Matrix3d C = cov.block<3, 3>(0, 0).cast<double>() + lambda * Eigen::Matrix3d::Identity();
      Eigen::Matrix3d C_inv = C.inverse();
      covariances[i].setZero();
      covariances[i].template block<3, 3>(0, 0) = (C_inv / C_inv.norm()).inverse();
    } else {
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Vector3d values;

      switch (regularization_method_) {
        default:
          std::cerr << "here must not be reached" << std::endl;
          abort();
        case RegularizationMethod::PLANE:
          values = Eigen::Vector3d(1, 1, 1e-3);
          break;
        case RegularizationMethod::MIN_EIG:
          values = svd.singularValues().array().max(1e-3);
          break;
        case RegularizationMethod::NORMALIZED_MIN_EIG:
          values = svd.singularValues() / svd.singularValues().maxCoeff();
          values = values.array().max(1e-3);
          break;
      }

      covariances[i].setZero();
      covariances[i].template block<3, 3>(0, 0) = svd.matrixU() * values.asDiagonal() * svd.matrixV().transpose();
    }
  }

  density = sum_k_sq_distances / cloud->size();

  return true;
}

template <typename PointSource, typename PointTarget>
  void NanoGICP<PointSource, PointTarget>::detectDegeneration(const Eigen::Matrix<double, 6, 6> &H)
  {
    this->full_attention_mode_ = false;
    this->d_need_world_ = Eigen::Vector3d::Zero();
    this->d_eigMax_world_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d H_rot = H.block<3, 3>(0, 0);
    Eigen::Matrix3d H_trans = H.block<3, 3>(3, 3);

    Eigen::JacobiSVD<Eigen::Matrix3d> svd_rot(H_rot, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::JacobiSVD<Eigen::Matrix3d> svd_trans(H_trans, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Vector3d eig_rot = svd_rot.singularValues();
    Eigen::Vector3d eig_trans = svd_trans.singularValues();

    ////   Degeneration detection
    // The degeneration detection logic should be placed here and set degeneration_state_ when degeneracy is detected.
    // It is temporarily left unset because the corresponding paper has not been accepted yet.
    // A simple implementation can determine degeneracy directly from the singular values of H_rot and H_trans.

    /////
    const double threshold_ = 0.05;
    switch (this->degeneration_state_)
    {
    case DegenerationState::TRANSLATION_DEGENERATED:
      this->d_eigMax_world_ = svd_trans.matrixU().col(0);
      if(eig_trans(2) < threshold_*eig_trans(0)){
        if(eig_trans(1) < threshold_*eig_trans(0)){
          // Two degenerate directions; visual constraints require full attention.
          this->full_attention_mode_ = true;
          this->expected_visual_eig_ = 1.0 * eig_trans(0);
        }else{
          // One degenerate direction.
          this->d_need_world_ = svd_trans.matrixU().col(2);
          this->expected_visual_eig_ = 1.0 * (eig_trans(0) + eig_trans(1)) / 2.0;
        }
      }else{
        // No degeneracy.
        this->degeneration_state_ = DegenerationState::NONE;
        ROS_ERROR_STREAM("Degeneration detected but eigenvalues do not meet the threshold criteria, which should not happen. Check the degeneration detection module.");
      }
      break;

    case DegenerationState::ROTATION_DEGENERATED:
      this->d_eigMax_world_ = svd_rot.matrixU().col(0);
      if(eig_rot(2) < threshold_*eig_rot(0)){
        if(eig_rot(1) < threshold_ * eig_rot(0)){
          this->full_attention_mode_ = true;
          this->expected_visual_eig_ = 1.0 * eig_rot(0);
        }else{
          this->d_need_world_ = svd_rot.matrixU().col(2);
          this->expected_visual_eig_ = 1.0 * (eig_rot(0) + eig_rot(1)) / 2.0;
        }
      }else{
        this->degeneration_state_ = DegenerationState::NONE;
        ROS_ERROR_STREAM("Degeneration detected but eigenvalues do not meet the threshold criteria, which should not happen. Check the degeneration detection module.");
      }
      break;

    case DegenerationState::NONE:
    case DegenerationState::ALL_DEGENERATED:
    default:
      break;
    }
  }


template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setInputImageFeatures(const std::vector<ImgFeatures>& previous_features,
                                                              const std::vector<ImgFeatures>& current_features,
                                                              const Eigen::Isometry3f& image_pose) {
  this->previous_img_features = previous_features;
  this->current_img_features = current_features;
  this->camera_pose = image_pose;
  this->first_linearize_ = true;
}

template <typename PointSource, typename PointTarget>
void NanoGICP<PointSource, PointTarget>::setCameraIntrinsics(const std::vector<double>& camera_intrinsics) {
  this->camera_fx_ = camera_intrinsics[0];
  this->camera_fy_ = camera_intrinsics[4];
  this->camera_cx_ = camera_intrinsics[2];
  this->camera_cy_ = camera_intrinsics[5];
}

}  // namespace nano_gicp
