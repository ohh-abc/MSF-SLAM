/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#include "Viewer.h"
#include "VisualizationConfig.h"
#include <pangolin/pangolin.h>

#include <mutex>

namespace ORB_SLAM3
{

Viewer::Viewer(System* pSystem, FrameDrawer *pFrameDrawer, MapDrawer *pMapDrawer, Tracking *pTracking, const string &strSettingPath, Settings* settings):
    both(false), mpSystem(pSystem), mpFrameDrawer(pFrameDrawer),mpMapDrawer(pMapDrawer), mpTracker(pTracking),
    mbFinishRequested(false), mbFinished(true), mbStopped(true), mbStopRequested(false)
{
    if(settings){
        newParameterLoader(settings);
    }
    else{

        cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);

        bool is_correct = ParseViewerParamFile(fSettings);

        if(!is_correct)
        {
            std::cerr << "**ERROR in the config file, the format is not correct**" << std::endl;
            try
            {
                throw -1;
            }
            catch(exception &e)
            {

            }
        }
    }

    mbStopTrack = false;
}

void Viewer::newParameterLoader(Settings *settings) {
    mImageViewerScale = 1.f;

    float fps = settings->fps();
    if(fps<1)
        fps=30;
    mT = 1e3/fps;

    cv::Size imSize = settings->newImSize();
    mImageHeight = imSize.height;
    mImageWidth = imSize.width;

    mImageViewerScale = settings->imageViewerScale();
    mViewpointX = settings->viewPointX();
    mViewpointY = settings->viewPointY();
    mViewpointZ = settings->viewPointZ();
    mViewpointF = settings->viewPointF();
}

bool Viewer::ParseViewerParamFile(cv::FileStorage &fSettings)
{
    bool b_miss_params = false;
    mImageViewerScale = 1.f;

    float fps = fSettings["Camera.fps"];
    if(fps<1)
        fps=30;
    mT = 1e3/fps;

    cv::FileNode node = fSettings["Camera.width"];
    if(!node.empty())
    {
        mImageWidth = node.real();
    }
    else
    {
        std::cerr << "*Camera.width parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Camera.height"];
    if(!node.empty())
    {
        mImageHeight = node.real();
    }
    else
    {
        std::cerr << "*Camera.height parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.imageViewScale"];
    if(!node.empty())
    {
        mImageViewerScale = node.real();
    }

    node = fSettings["Viewer.ViewpointX"];
    if(!node.empty())
    {
        mViewpointX = node.real();
    }
    else
    {
        std::cerr << "*Viewer.ViewpointX parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.ViewpointY"];
    if(!node.empty())
    {
        mViewpointY = node.real();
    }
    else
    {
        std::cerr << "*Viewer.ViewpointY parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.ViewpointZ"];
    if(!node.empty())
    {
        mViewpointZ = node.real();
    }
    else
    {
        std::cerr << "*Viewer.ViewpointZ parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.ViewpointF"];
    if(!node.empty())
    {
        mViewpointF = node.real();
    }
    else
    {
        std::cerr << "*Viewer.ViewpointF parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    return !b_miss_params;
}

void Viewer::Run()
{
    mbFinished = false;
    mbStopped = false;

    // Keep the same two-window layout as ORB-SLAM3: Pangolin displays the 3D
    // map, while OpenCV owns a separate window for the tracked camera frame.
    pangolin::CreateWindowAndBind("ORB-SLAM3: Map Viewer", 1024, 768);

    // 3D mouse handler requires depth testing to be enabled.
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    pangolin::CreatePanel("menu")
        .SetBounds(0.0, 1.0, 0.0, pangolin::Attach::Pix(175));

    pangolin::Var<bool> menuFollowCamera("menu.Follow Camera", false, true);
    pangolin::Var<bool> menuCamView("menu.Camera View", false, false);
    pangolin::Var<bool> menuTopView("menu.Top View", false, false);
    pangolin::Var<bool> menuShowPoints("menu.Show Points", true, true);
    pangolin::Var<bool> menuShowKeyFrames("menu.Show KeyFrames", true, true);
    pangolin::Var<bool> menuShowGraph("menu.Show Graph", false, true);
    pangolin::Var<bool> menuShowInertialGraph("menu.Show Inertial Graph", true, true);
    pangolin::Var<bool> menuLocalizationMode("menu.Localization Mode", false, true);
    pangolin::Var<bool> menuReset("menu.Reset", false, false);
    pangolin::Var<bool> menuStop("menu.Stop", false, false);
    pangolin::Var<bool> menuStepByStep("menu.Step By Step", false, true);
    pangolin::Var<bool> menuStep("menu.Step", false, false);
    pangolin::Var<bool> menuShowOptLba("menu.Show LBA opt", false, true);

    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, mViewpointF, mViewpointF,
                                   512, 389, 0.1, 1000),
        pangolin::ModelViewLookAt(mViewpointX, mViewpointY, mViewpointZ,
                                  0, 0, 0, 0.0, -1.0, 0.0));

    pangolin::View& d_cam = pangolin::CreateDisplay()
        .SetBounds(0.0, 1.0, pangolin::Attach::Pix(175), 1.0,
                   -1024.0f / 768.0f)
        .SetHandler(new pangolin::Handler3D(s_cam));

    pangolin::OpenGlMatrix Twc, Ow;
    Twc.SetIdentity();
    Ow.SetIdentity();

    cv::namedWindow("ORB-SLAM3: Current Frame");

    bool bFollow = true;
    bool bLocalizationMode = false;
    bool bStepByStep = false;
    bool bCameraView = true;

    if (mpTracker->mSensor == mpSystem->MONOCULAR ||
        mpTracker->mSensor == mpSystem->STEREO ||
        mpTracker->mSensor == mpSystem->RGBD)
    {
        menuShowGraph = true;
    }

    float trackedImageScale = mpTracker->GetImageScale();

    cout << "Starting the Viewer" << endl;
    while (1)
    {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        mpMapDrawer->GetCurrentOpenGLCameraMatrix(Twc, Ow);

        if (mbStopTrack)
        {
            menuStepByStep = true;
            mbStopTrack = false;
        }

        if (menuFollowCamera && bFollow)
        {
            if (bCameraView)
                s_cam.Follow(Twc);
            else
                s_cam.Follow(Ow);
        }
        else if (menuFollowCamera && !bFollow)
        {
            if (bCameraView)
            {
                s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                    1024, 768, mViewpointF, mViewpointF,
                    512, 389, 0.1, 1000));
                s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                    mViewpointX, mViewpointY, mViewpointZ,
                    0, 0, 0, 0.0, -1.0, 0.0));
                s_cam.Follow(Twc);
            }
            else
            {
                s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                    1024, 768, 3000, 3000, 512, 389, 0.1, 1000));
                s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                    0, 0.01, 10, 0, 0, 0, 0.0, 0.0, 1.0));
                s_cam.Follow(Ow);
            }
            bFollow = true;
        }
        else if (!menuFollowCamera && bFollow)
        {
            bFollow = false;
        }

        if (menuCamView)
        {
            menuCamView = false;
            bCameraView = true;
            s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                1024, 768, mViewpointF, mViewpointF,
                512, 389, 0.1, 10000));
            s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                mViewpointX, mViewpointY, mViewpointZ,
                0, 0, 0, 0.0, -1.0, 0.0));
            s_cam.Follow(Twc);
        }

        if (menuTopView && mpMapDrawer->mpAtlas->isImuInitialized())
        {
            menuTopView = false;
            bCameraView = false;
            s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                1024, 768, 3000, 3000, 512, 389, 0.1, 10000));
            s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                0, 0.01, 50, 0, 0, 0, 0.0, 0.0, 1.0));
            s_cam.Follow(Ow);
        }

        if (menuLocalizationMode && !bLocalizationMode)
        {
            mpSystem->ActivateLocalizationMode();
            bLocalizationMode = true;
        }
        else if (!menuLocalizationMode && bLocalizationMode)
        {
            mpSystem->DeactivateLocalizationMode();
            bLocalizationMode = false;
        }

        if (menuStepByStep && !bStepByStep)
        {
            mpTracker->SetStepByStep(true);
            bStepByStep = true;
        }
        else if (!menuStepByStep && bStepByStep)
        {
            mpTracker->SetStepByStep(false);
            bStepByStep = false;
        }

        if (menuStep)
        {
            mpTracker->mbStep = true;
            menuStep = false;
        }

        d_cam.Activate(s_cam);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        mpMapDrawer->DrawCurrentCamera(Twc);

        if (menuShowKeyFrames || menuShowGraph || menuShowInertialGraph || menuShowOptLba)
        {
            mpMapDrawer->DrawKeyFrames(menuShowKeyFrames, menuShowGraph,
                                       menuShowInertialGraph, menuShowOptLba);
        }

        if (menuShowPoints)
        {
            mpMapDrawer->DrawMapPoints();
        }

        pangolin::FinishFrame();

        cv::Mat toShow;
        cv::Mat im = mpFrameDrawer->DrawFrame(trackedImageScale);
        if (both)
        {
            cv::Mat imRight = mpFrameDrawer->DrawRightFrame(trackedImageScale);
            cv::hconcat(im, imRight, toShow);
        }
        else
        {
            toShow = im;
        }

        if (mImageViewerScale != 1.f)
        {
            int width = toShow.cols * mImageViewerScale;
            int height = toShow.rows * mImageViewerScale;
            cv::resize(toShow, toShow, cv::Size(width, height));
        }

        // Preserve MSF-SLAM's dynamic-object overlay in the separate frame
        // window without changing the standard ORB-SLAM3 window arrangement.
        {
            std::unique_lock<std::mutex> lock(mMutexPAFinsh);
            if (!mDynamicMask.empty() || !mmDetectMap.empty())
            {
                // In stereo mode only the left half corresponds to the
                // detector input. The status bar below the image must also be
                // excluded from the mask overlay.
                const int contentWidth = both ? toShow.cols / 2 : toShow.cols;
                int contentHeight = toShow.rows;
                if (!mDynamicMask.empty() && mDynamicMask.cols > 0)
                {
                    contentHeight = std::min(
                        toShow.rows,
                        std::max(1, static_cast<int>(std::lround(
                            static_cast<double>(mDynamicMask.rows) *
                            contentWidth / mDynamicMask.cols))));
                }
                const cv::Rect imageBounds(0, 0, contentWidth, contentHeight);
                const float sx = !mDynamicMask.empty()
                                     ? static_cast<float>(contentWidth) /
                                           mDynamicMask.cols
                                     : 1.f;
                const float sy = !mDynamicMask.empty()
                                     ? static_cast<float>(contentHeight) /
                                           mDynamicMask.rows
                                     : 1.f;

                // Render the segmentation mask before the boxes so labels and
                // tracking features remain easy to read.
                if (kShowDynamicMaskOverlay && !mDynamicMask.empty())
                {
                    cv::Mat maskMono;
                    if (mDynamicMask.channels() == 1)
                        maskMono = mDynamicMask;
                    else if (mDynamicMask.channels() == 3)
                        cv::cvtColor(mDynamicMask, maskMono,
                                     cv::COLOR_BGR2GRAY);
                    else if (mDynamicMask.channels() == 4)
                        cv::cvtColor(mDynamicMask, maskMono,
                                     cv::COLOR_BGRA2GRAY);

                    if (!maskMono.empty())
                    {
                        cv::Mat displayMask;
                        cv::resize(maskMono, displayMask, imageBounds.size(),
                                   0, 0, cv::INTER_NEAREST);
                        cv::threshold(displayMask, displayMask, 0, 255,
                                      cv::THRESH_BINARY);

                        cv::Mat imageRoi = toShow(imageBounds);
                        cv::Mat maskColor(imageRoi.size(), imageRoi.type(),
                                          kDynamicMaskOverlayColor);
                        cv::Mat blended;
                        cv::addWeighted(imageRoi, 1.0 - kDynamicMaskOverlayAlpha,
                                        maskColor, kDynamicMaskOverlayAlpha,
                                        0, blended);
                        blended.copyTo(imageRoi, displayMask);

                        std::vector<std::vector<cv::Point>> contours;
                        cv::findContours(displayMask.clone(), contours,
                                         cv::RETR_EXTERNAL,
                                         cv::CHAIN_APPROX_SIMPLE);
                        cv::drawContours(toShow, contours, -1,
                                         kDynamicMaskOverlayColor, 1,
                                         cv::LINE_AA);
                    }
                }

                for (const auto& detection : mmDetectMap)
                {
                    for (const cv::Rect2i& box : detection.second)
                    {
                        cv::Rect scaledBox(
                            static_cast<int>(box.x * sx),
                            static_cast<int>(box.y * sy),
                            static_cast<int>(box.width * sx),
                            static_cast<int>(box.height * sy));
                        scaledBox &= imageBounds;
                        if (scaledBox.empty())
                            continue;

                        if (!kShowDynamicMaskOverlay)
                        {
                            cv::Mat roi = toShow(scaledBox);
                            cv::Mat color(roi.size(), CV_8UC3,
                                          cv::Scalar(40, 120, 255));
                            cv::addWeighted(color, 0.15, roi, 0.85, 0, roi);
                        }
                        cv::rectangle(toShow, scaledBox,
                                      cv::Scalar(40, 170, 255), 2, cv::LINE_AA);

                        int baseline = 0;
                        cv::Size textSize = cv::getTextSize(
                            detection.first, cv::FONT_HERSHEY_SIMPLEX,
                            0.45, 1, &baseline);
                        cv::Rect labelBackground(
                            scaledBox.x,
                            scaledBox.y - textSize.height - 6,
                            textSize.width + 8,
                            textSize.height + 6);
                        if (labelBackground.y >= 0)
                        {
                            cv::rectangle(toShow, labelBackground,
                                          cv::Scalar(20, 80, 180),
                                          cv::FILLED);
                        }
                        cv::putText(toShow, detection.first,
                                    cv::Point(scaledBox.x + 4,
                                              scaledBox.y - 3),
                                    cv::FONT_HERSHEY_SIMPLEX, 0.45,
                                    cv::Scalar(220, 235, 255), 1,
                                    cv::LINE_AA);
                    }
                }
            }
        }

        cv::imshow("ORB-SLAM3: Current Frame", toShow);
        cv::waitKey(static_cast<int>(mT));

        if (menuReset)
        {
            menuShowGraph = true;
            menuShowInertialGraph = true;
            menuShowKeyFrames = true;
            menuShowPoints = true;
            menuLocalizationMode = false;
            if (bLocalizationMode)
                mpSystem->DeactivateLocalizationMode();
            bLocalizationMode = false;
            bFollow = true;
            menuFollowCamera = true;
            mpSystem->ResetActiveMap();
            menuReset = false;
        }

        if (menuStop)
        {
            if (bLocalizationMode)
                mpSystem->DeactivateLocalizationMode();

            mpSystem->Shutdown();
            mpSystem->SaveTrajectoryTUM("CameraTrajectory.txt");
            mpSystem->SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");
            menuStop = false;
        }

        if (Stop())
        {
            while (isStopped())
            {
                usleep(3000);
            }
        }

        if (CheckFinish())
            break;
    }

    cv::destroyWindow("ORB-SLAM3: Current Frame");
    SetFinish();
}
void Viewer::RequestFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    mbFinishRequested = true;
}

bool Viewer::CheckFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    return mbFinishRequested;
}

void Viewer::SetFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    mbFinished = true;
}

bool Viewer::isFinished()
{
    unique_lock<mutex> lock(mMutexFinish);
    return mbFinished;
}

void Viewer::RequestStop()
{
    unique_lock<mutex> lock(mMutexStop);
    if(!mbStopped)
        mbStopRequested = true;
}

bool Viewer::isStopped()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopped;
}

bool Viewer::Stop()
{
    unique_lock<mutex> lock(mMutexStop);
    unique_lock<mutex> lock2(mMutexFinish);

    if(mbFinishRequested)
        return false;
    else if(mbStopRequested)
    {
        mbStopped = true;
        mbStopRequested = false;
        return true;
    }

    return false;

}

void Viewer::Release()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopped = false;
}

/*void Viewer::SetTrackingPause()
{
    mbStopTrack = true;
}*/

}
