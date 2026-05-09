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
#include <pangolin/pangolin.h>
#include <pangolin/display/default_font.h>
#include <pangolin/gl/gldraw.h>
#include <filesystem>

#include <mutex>
#include <iomanip>
#include <chrono>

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
    mbStopped  = false;

    // ──────────────────────────────────────────────────────────────────────────
    // Window layout  (1440 × 900)
    //
    //  ┌──────────┬─────────────────────────────────────┐
    //  │          │                                     │
    //  │  Control │          3D Map View                │
    //  │  Panel   │          (top 62%)                  │
    //  │  220 px  │                                     │
    //  │          ├───────────────────┬─────────────────┤
    //  │          │  Current Frame    │  Live Stats     │
    //  │          │  (bottom 38%)     │  panel          │
    //  └──────────┴───────────────────┴─────────────────┘
    // ──────────────────────────────────────────────────────────────────────────
    static const int   kWinW       = 1280;
    static const int   kWinH       = 720;
    static const int   kPanelW     = 175;           // left control panel
    // Frame strip: 240px fits a 0.5x scaled 640x480 camera image exactly
    static const int   kFramePaneH = 240;
    static const float kSplitY     = (float)kFramePaneH / (float)kWinH;
    // 3D pane actual pixel dimensions
    static const int   kCamW       = kWinW - kPanelW;          // 1105
    static const int   kCamH       = kWinH - kFramePaneH;      // 480

    pangolin::CreateWindowAndBind("MSF-SLAM", kWinW, kWinH);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // ── Left control panel ────────────────────────────────────────────────────
    pangolin::CreatePanel("menu")
        .SetBounds(0.0, 1.0, 0.0, pangolin::Attach::Pix(kPanelW));

    pangolin::Var<bool> menuFollowCamera    ("menu.Follow Camera",   true,  true);
    pangolin::Var<bool> menuCamView         ("menu.Camera View",     false, false);
    pangolin::Var<bool> menuTopView         ("menu.Top View",        false, false);
    pangolin::Var<bool> menuShowPoints      ("menu.Show Points",     true,  true);
    pangolin::Var<bool> menuShowKeyFrames   ("menu.Show KeyFrames",  true,  true);
    pangolin::Var<bool> menuShowGraph       ("menu.Covis Graph",     false, true);
    pangolin::Var<bool> menuShowInertialGraph("menu.IMU Graph",      true,  true);
    pangolin::Var<bool> menuShowOptLba      ("menu.LBA Regions",     false, true);
    pangolin::Var<bool> menuLocalizationMode("menu.Localize Only",   false, true);
    pangolin::Var<bool> menuStepByStep      ("menu.Step-by-Step",    false, true);
    pangolin::Var<bool> menuStep            ("menu.Step",            false, false);
    pangolin::Var<bool> menuReset           ("menu.Reset Map",       false, false);
    pangolin::Var<bool> menuStop            ("menu.Save & Quit",     false, false);

    // ── 3D render state ───────────────────────────────────────────────────────
    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(kCamW, kCamH,
                                   mViewpointF, mViewpointF,
                                   kCamW / 2, kCamH / 2,
                                   0.01, 2000),
        pangolin::ModelViewLookAt(mViewpointX, mViewpointY, mViewpointZ,
                                  0, 0, 0,  0.0, -1.0, 0.0)
    );

    // ── 3D map display (upper right) ──────────────────────────────────────────
    pangolin::View& d_cam = pangolin::CreateDisplay()
        .SetBounds(kSplitY, 1.0,
                   pangolin::Attach::Pix(kPanelW), 1.0,
                   -(float)kCamW / (float)kCamH)
        .SetHandler(new pangolin::Handler3D(s_cam));

    // ── Frame strip (bottom right, full width; image letterboxed inside) ─────
    pangolin::View& d_frame = pangolin::CreateDisplay()
        .SetBounds(0.0, kSplitY,
                   pangolin::Attach::Pix(kPanelW), 1.0);

    // Placeholder texture — will be resized on first real frame
    pangolin::GlTexture frameTexture(640, 480, GL_RGB, false, 0, GL_RGB, GL_UNSIGNED_BYTE);

    pangolin::OpenGlMatrix Twc, Ow;
    Twc.SetIdentity();
    Ow.SetIdentity();

    bool bFollow           = true;
    bool bLocalizationMode = false;
    bool bStepByStep       = false;
    bool bCameraView       = true;

    if (mpTracker->mSensor == mpSystem->MONOCULAR ||
        mpTracker->mSensor == mpSystem->STEREO     ||
        mpTracker->mSensor == mpSystem->RGBD)
        menuShowGraph = true;

    float trackedImageScale = mpTracker->GetImageScale();

    // Reusable lambda: draw a floor grid (xz plane, Core-Profile-safe via Pangolin)
    auto DrawGrid = [&]()
    {
        // glDraw_y0 uses vertex arrays internally, avoids deprecated immediate-mode
        // (glBegin/glEnd/glColor4f all removed in Core Profile -> GL_INVALID_OPERATION)
        pangolin::glDraw_y0(0.5f, 20);
    };

    std::cout << "Starting the Viewer" << std::endl;
    auto tFpsLast = std::chrono::steady_clock::now();
    double viewerFps = 0.0;
    while (1)
    {
        mpMapDrawer->GetCurrentOpenGLCameraMatrix(Twc, Ow);

        if (mbStopTrack) { menuStepByStep = true; mbStopTrack = false; }

        // ── Camera follow / mode handling ─────────────────────────────────────
        if (menuFollowCamera && bFollow)
        {
            s_cam.Follow(bCameraView ? Twc : Ow);
        }
        else if (menuFollowCamera && !bFollow)
        {
            if (bCameraView) {
                s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                    kCamW, kCamH, mViewpointF, mViewpointF,
                    kCamW/2, kCamH/2, 0.01, 2000));
                s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                    mViewpointX, mViewpointY, mViewpointZ, 0,0,0, 0,-1,0));
                s_cam.Follow(Twc);
            } else {
                s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                    kCamW, kCamH, 3000, 3000,
                    kCamW/2, kCamH/2, 0.01, 2000));
                s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                    0, 0.01, 10, 0,0,0, 0,0,1));
                s_cam.Follow(Ow);
            }
            bFollow = true;
        }
        else if (!menuFollowCamera && bFollow) { bFollow = false; }

        if (menuCamView)
        {
            menuCamView = false; bCameraView = true;
            s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                kCamW, kCamH, mViewpointF, mViewpointF,
                kCamW/2, kCamH/2, 0.01, 10000));
            s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(
                mViewpointX, mViewpointY, mViewpointZ, 0,0,0, 0,-1,0));
            s_cam.Follow(Twc);
        }
        if (menuTopView && mpMapDrawer->mpAtlas->isImuInitialized())
        {
            menuTopView = false; bCameraView = false;
            s_cam.SetProjectionMatrix(pangolin::ProjectionMatrix(
                kCamW, kCamH, 3000, 3000,
                kCamW/2, kCamH/2, 0.01, 10000));
            s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(0,0.01,50,0,0,0,0,0,1));
            s_cam.Follow(Ow);
        }

        if (menuLocalizationMode && !bLocalizationMode)
            { mpSystem->ActivateLocalizationMode();   bLocalizationMode = true;  }
        else if (!menuLocalizationMode && bLocalizationMode)
            { mpSystem->DeactivateLocalizationMode(); bLocalizationMode = false; }

        if (menuStepByStep && !bStepByStep)
            { mpTracker->SetStepByStep(true);  bStepByStep = true;  }
        else if (!menuStepByStep && bStepByStep)
            { mpTracker->SetStepByStep(false); bStepByStep = false; }

        if (menuStep) { mpTracker->mbStep = true; menuStep = false; }

        // ── 3D Map pane ───────────────────────────────────────────────────────
        glClearColor(0.10f, 0.11f, 0.13f, 1.0f);
        d_cam.ActivateScissorAndClear(s_cam);    // clear + activate + apply camera
        DrawGrid();
        mpMapDrawer->DrawCurrentCamera(Twc);
        if (menuShowKeyFrames || menuShowGraph || menuShowInertialGraph || menuShowOptLba)
            mpMapDrawer->DrawKeyFrames(menuShowKeyFrames, menuShowGraph,
                                       menuShowInertialGraph, menuShowOptLba);
        if (menuShowPoints) mpMapDrawer->DrawMapPoints();

        // ── Stats overlay (top-left of 3D map, window-coord text) ─────────────
        {
            int state = mpSystem->GetTrackingState();
            const char* stateStr = "UNKNOWN";
            float sr = 0.6f, sg = 0.6f, sb = 0.6f;
            switch (state) {
                case 0: stateStr="NOT READY";       sr=.50f; sg=.50f; sb=.50f; break;
                case 1: stateStr="NO IMAGES";       sr=.50f; sg=.50f; sb=.50f; break;
                case 2: stateStr="INITIALIZING";    sr=.30f; sg=.80f; sb=1.0f; break;
                case 3: stateStr="TRACKING OK";     sr=.20f; sg=1.0f; sb=.50f; break;
                case 4: stateStr="RECENTLY LOST";   sr=1.0f; sg=.70f; sb=.20f; break;
                case 5: stateStr="TRACKING LOST";   sr=1.0f; sg=.30f; sb=.20f; break;
                case 6: stateStr="NOT INITIALIZED"; sr=.30f; sg=.80f; sb=1.0f; break;
            }
            const int tx = d_cam.v.l + 8;
            const int ty = d_cam.v.b + d_cam.v.h - 20;
            glDisable(GL_DEPTH_TEST);
            glColor3f(sr, sg, sb);
            double trackFps = mpTracker->mTrackFps.load(std::memory_order_relaxed);
            pangolin::default_font().Text(
                "%s  |  Maps:%d  KFs:%d  MPs:%d  |  Track FPS:%.1f",
                stateStr,
                mpMapDrawer->mpAtlas->CountMaps(),
                mpMapDrawer->mpAtlas->KeyFramesInMap(),
                mpMapDrawer->mpAtlas->MapPointsInMap(),
                trackFps
            ).DrawWindow(tx, ty);
            glEnable(GL_DEPTH_TEST);
        }
        // ActivateScissorAndClear leaves GL_SCISSOR_TEST enabled — must clear it
        // before drawing in d_frame, otherwise the clear below would erase d_cam.
        glDisable(GL_SCISSOR_TEST);

        // ── Frame pane (current frame as embedded texture) ────────────────────
        {
            cv::Mat im = mpFrameDrawer->DrawFrame(trackedImageScale);
            if (both) {
                cv::Mat imRight = mpFrameDrawer->DrawRightFrame(trackedImageScale);
                cv::hconcat(im, imRight, im);
            }
            if (mImageViewerScale != 1.f)
                cv::resize(im, im, cv::Size((int)(im.cols * mImageViewerScale),
                                            (int)(im.rows * mImageViewerScale)));

            // Overlay YOLO bounding boxes on the frame
            {
                std::unique_lock<std::mutex> lock(mMutexPAFinsh);
                if (!mmDetectMap.empty()) {
                    float sx = !mDynamicMask.empty() ? (float)im.cols / mDynamicMask.cols : 1.f;
                    float sy = !mDynamicMask.empty() ? (float)im.rows / mDynamicMask.rows : 1.f;
                    for (auto& kv : mmDetectMap) {
                        for (auto& box : kv.second) {
                            cv::Rect sb(
                                (int)(box.x * sx), (int)(box.y * sy),
                                (int)(box.width * sx), (int)(box.height * sy));
                            // Semi-transparent fill
                            cv::Mat roi = im(sb & cv::Rect(0,0,im.cols,im.rows));
                            cv::Mat color(roi.size(), CV_8UC3, cv::Scalar(40,120,255));
                            cv::addWeighted(color, 0.15, roi, 0.85, 0, roi);
                            cv::rectangle(im, sb, cv::Scalar(40,170,255), 2, cv::LINE_AA);
                            // Label with dark background pill
                            std::string label = kv.first;
                            int base = 0;
                            cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                                          0.45, 1, &base);
                            cv::Rect pill(sb.x, sb.y - ts.height - 6,
                                          ts.width + 8, ts.height + 6);
                            if (pill.y >= 0)
                                cv::rectangle(im, pill, cv::Scalar(20,80,180), cv::FILLED);
                            cv::putText(im, label,
                                        cv::Point(sb.x + 4, sb.y - 3),
                                        cv::FONT_HERSHEY_SIMPLEX, 0.45,
                                        cv::Scalar(220,235,255), 1, cv::LINE_AA);
                        }
                    }
                }
            }

            // Ensure image is CV_8UC3 before uploading to OpenGL.
            // TUM/other datasets may load PNG as 16-bit (CV_16UC1/CV_16UC3) via
            // IMREAD_UNCHANGED, which would overflow when interpreted as GL_UNSIGNED_BYTE,
            // producing blue-cyan artifacts.
            if (!im.isContinuous()) im = im.clone();
            cv::Mat rgb;
            if (im.depth() != CV_8U) {
                im.convertTo(rgb, CV_8UC3);
            } else if (im.channels() == 1) {
                cv::cvtColor(im, rgb, cv::COLOR_GRAY2RGB);
            } else {
                cv::cvtColor(im, rgb, cv::COLOR_BGR2RGB);
            }

            // Upload to GL texture and render into d_frame pane
            if (rgb.cols != (int)frameTexture.width ||
                rgb.rows != (int)frameTexture.height)
            {
                frameTexture.Reinitialise(rgb.cols, rgb.rows,
                                          GL_RGB, false, 0,
                                          GL_RGB, GL_UNSIGNED_BYTE);
            }
            // Drain any accumulated GL errors (e.g. from Pangolin's own legacy calls)
            // before Pangolin's CheckGlDieOnError fires inside Upload()
            while (glGetError() != GL_NO_ERROR) {}
            frameTexture.Upload(rgb.data, GL_RGB, GL_UNSIGNED_BYTE);

            // ActivateAndScissor: sets scissor rect to d_frame bounds + activates viewport
            // Then glClear is bounded to d_frame area only.
            glClearColor(0.05f, 0.05f, 0.06f, 1.0f);
            d_frame.ActivateAndScissor();
            glDisable(GL_DEPTH_TEST);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            // Letterbox: render at original aspect ratio, centred in the pane
            {
                const float fw = (float)d_frame.v.w;
                const float fh = (float)d_frame.v.h;
                const float imgAspect = (float)rgb.cols / (float)rgb.rows;
                const float paneAspect = fw / fh;
                int rw, rh, rx, ry;
                if (imgAspect > paneAspect) {
                    rw = (int)fw;  rh = (int)(fw / imgAspect);
                    rx = 0;        ry = ((int)fh - rh) / 2;
                } else {
                    rh = (int)fh;  rw = (int)(fh * imgAspect);
                    rx = ((int)fw - rw) / 2;  ry = 0;
                }
                glViewport(d_frame.v.l + rx, d_frame.v.b + ry, rw, rh);
                // glColor3f removed in Core Profile; RenderToViewportFlipY uses its own shader
                frameTexture.RenderToViewportFlipY();
                glViewport(d_frame.v.l, d_frame.v.b, d_frame.v.w, d_frame.v.h);
            }
            glDisable(GL_SCISSOR_TEST);
            glEnable(GL_DEPTH_TEST);
        }

        pangolin::FinishFrame();

        // ── FPS measurement ───────────────────────────────────────────────────
        {
            auto tFpsNow = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(tFpsNow - tFpsLast).count();
            if (dt > 0.0)
                viewerFps = viewerFps * 0.85 + (1.0 / dt) * 0.15;
            tFpsLast = tFpsNow;
        }

        // ── Menu actions ──────────────────────────────────────────────────────
        if (menuReset)
        {
            menuShowGraph = true; menuShowInertialGraph = true;
            menuShowKeyFrames = true; menuShowPoints = true;
            if (bLocalizationMode) mpSystem->DeactivateLocalizationMode();
            bLocalizationMode = false; bFollow = true; menuFollowCamera = true;
            mpSystem->ResetActiveMap();
            menuReset = false;
        }
        if (menuStop)
        {
            if (bLocalizationMode) mpSystem->DeactivateLocalizationMode();
            mpSystem->Shutdown();
            mpSystem->SaveTrajectoryTUM("CameraTrajectory.txt");
            mpSystem->SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");
            menuStop = false;
        }

        if (Stop()) { while (isStopped()) usleep(3000); }
        if (CheckFinish()) break;

        // Throttle to configured FPS (no separate cv::waitKey needed)
        usleep((int)(mT * 1000));
    }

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
