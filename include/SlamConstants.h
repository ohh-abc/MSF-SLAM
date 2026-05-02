/**
 * SlamConstants.h
 *
 * Centralized compile-time constants for MSF-SLAM.
 * Replace magic numbers scattered across the codebase with named constants.
 */

#ifndef SLAM_CONSTANTS_H
#define SLAM_CONSTANTS_H

namespace ORB_SLAM3 {
namespace Constants {

// ─── Depth / RGB-D ────────────────────────────────────────────────────────────
constexpr float kMinDepth          = 0.3f;    // [m] minimum valid depth
constexpr float kMaxDepth          = 5.0f;    // [m] maximum valid depth (indoor)
constexpr float kDepthMapFactor    = 5000.0f; // TUM depth scale (1m → 5000 units)

// ─── Tracking quality thresholds ─────────────────────────────────────────────
constexpr int   kMinTrackedPointsOK    = 50;  // Minimum matched map points to stay OK
constexpr int   kMinTrackedPointsWeak  = 25;  // Below this → RECENTLY_LOST
constexpr int   kMinInitMapPoints      = 100; // Minimum map points after initialization

// ─── Keyframe decisions ───────────────────────────────────────────────────────
constexpr int   kMaxFramesSinceLastKF  = 30;  // Force new KF after this many frames
constexpr float kMinKeyFrameScore      = 0.75f; // Minimum DBoW2 score to accept KF
constexpr float kRefRatio              = 0.9f;  // KF insertion: matched / reference ratio

// ─── Loop closing ─────────────────────────────────────────────────────────────
constexpr float kLoopScoreThreshold    = 0.75f; // DBoW2 score threshold for loop candidate
constexpr int   kMinConsistentGroups   = 3;     // Consecutive consistent detections required

// ─── IMU ──────────────────────────────────────────────────────────────────────
constexpr double kMaxIMUPeriod         = 0.01;  // [s] 100 Hz IMU sanity check
constexpr float  kGyroscopeNoiseDensity  = 1.7e-4f;
constexpr float  kAccelerometerNoiseDensity = 2.0e-3f;

// ─── Optical flow detector ────────────────────────────────────────────────────
constexpr float kOptFlowDeviationThresh  = 2.0f; // [px] residual above which point is dynamic
constexpr int   kOptFlowMinClusterSize   = 5;    // Minimum cluster size for dynamic region
constexpr int   kOptFlowTemporalWindow   = 3;    // Number of frames for temporal smoothing

// ─── Dense mapping defaults ───────────────────────────────────────────────────
constexpr float kTSDFTruncation        = 0.04f;  // [m]
constexpr float kVoxelResolution       = 0.002f; // [m] 2 mm
constexpr float kConfidenceReward      = 0.1f;
constexpr float kConfidencePunish      = 0.3f;
constexpr float kSurviveThreshold      = 0.3f;

// ─── Visualization (Viewer / MapDrawer) ───────────────────────────────────────
constexpr int   kViewerWindowWidth     = 1280;
constexpr int   kViewerWindowHeight    = 720;
constexpr float kViewerFPS             = 30.0f;

} // namespace Constants
} // namespace ORB_SLAM3

#endif // SLAM_CONSTANTS_H
