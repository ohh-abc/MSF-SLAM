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

#include<iostream>
#include<algorithm>
#include<fstream>
#include<chrono>
#include<cstdlib>
#include<string>

#include<opencv2/core/core.hpp>

#include<System.h>
#include<filesystem>

using namespace std;

void LoadImages(const string &strAssociationFilename, vector<string> &vstrImageFilenamesRGB,
                vector<string> &vstrImageFilenamesD, vector<double> &vTimestamps,
                vector<string> &vRgbTimestamps, vector<string> &vDepthTimestamps);

int main(int argc, char **argv)
{
    if(argc != 5)
    {
        cerr << endl << "Usage: ./rgbd_tum path_to_vocabulary path_to_settings path_to_sequence path_to_association" << endl;
        return 1;
    }

    // Retrieve paths to images
    vector<string> vstrImageFilenamesRGB;
    vector<string> vstrImageFilenamesD;
    vector<double> vTimestamps;
    vector<string> vRgbTimestamps;
    vector<string> vDepthTimestamps;
    string strAssociationFilename = string(argv[4]);
    LoadImages(strAssociationFilename, vstrImageFilenamesRGB, vstrImageFilenamesD, vTimestamps,
               vRgbTimestamps, vDepthTimestamps);

    // Check consistency in the number of images and depthmaps
    int nImages = vstrImageFilenamesRGB.size();
    if(vstrImageFilenamesRGB.empty())
    {
        cerr << endl << "No images found in provided path." << endl;
        return 1;
    }
    else if(vstrImageFilenamesD.size()!=vstrImageFilenamesRGB.size())
    {
        cerr << endl << "Different number of images for rgb and depth." << endl;
        return 1;
    }

    // Create SLAM system. It initializes all system threads and gets ready to process frames.
    string strDatasetName = std::filesystem::path(string(argv[3])).filename().string();
    bool bUseViewer = true;
    if(const char* no_viewer = std::getenv("MSF_NO_VIEWER"))
        bUseViewer = std::string(no_viewer) == "0";
    ORB_SLAM3::System SLAM(argv[1],argv[2],ORB_SLAM3::System::RGBD,bUseViewer,0,strDatasetName);
    if(const char* no_dense = std::getenv("MSF_NO_DENSE"))
    {
        if(std::string(no_dense) != "0")
            SLAM.EnableDenseMapping(false);
    }
    float imageScale = SLAM.GetImageScale();

    // Vector for tracking time statistics
    vector<float> vTimesTrack;
    vTimesTrack.resize(nImages);

    if(const char* max_frames = std::getenv("MSF_MAX_FRAMES"))
    {
        int limit = std::atoi(max_frames);
        if(limit > 0 && limit < nImages)
        {
            cout << "[Experiment] MSF_MAX_FRAMES=" << limit
                 << " truncates this run; do not use it for the paper export." << endl;
            nImages = limit;
        }
    }

    cout << endl << "-------" << endl;
    cout << "Start processing sequence ..." << endl;
    cout << "Images in the sequence: " << nImages << endl << endl;

    // Main loop
    cv::Mat imRGB, imD;
    for(int ni=0; ni<nImages; ni++)
    {
        // Read image and depthmap from file
        imRGB = cv::imread(string(argv[3])+"/"+vstrImageFilenamesRGB[ni],cv::IMREAD_COLOR); // BGR 8-bit for display
        imD = cv::imread(string(argv[3])+"/"+vstrImageFilenamesD[ni],cv::IMREAD_UNCHANGED); // 16-bit depth stays as-is
        double tframe = vTimestamps[ni];

        if(imRGB.empty())
        {
            cerr << endl << "Failed to load image at: "
                 << string(argv[3]) << "/" << vstrImageFilenamesRGB[ni] << endl;
            return 1;
        }

        if(imageScale != 1.f)
        {
            int width = imRGB.cols * imageScale;
            int height = imRGB.rows * imageScale;
            cv::resize(imRGB, imRGB, cv::Size(width, height));
            cv::resize(imD, imD, cv::Size(width, height));
        }

#ifdef COMPILEDWITHC14
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#else
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#endif

        // Pass the image to the SLAM system (传入完整文件路径用于保存可视化结果)
        SLAM.SetExportFrameMeta(vRgbTimestamps[ni], vDepthTimestamps[ni],
                                vstrImageFilenamesRGB[ni], vstrImageFilenamesD[ni], ni);
        SLAM.TrackRGBD(imRGB, imD, tframe, vector<ORB_SLAM3::IMU::Point>(), vstrImageFilenamesRGB[ni]);

#ifdef COMPILEDWITHC14
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#else
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#endif

        double ttrack= std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();

        vTimesTrack[ni]=ttrack;

        // Wait to load the next frame
        double T=0;
        if(ni<nImages-1)
            T = vTimestamps[ni+1]-tframe;
        else if(ni>0)
            T = tframe-vTimestamps[ni-1];

        if(ttrack<T)
            usleep((T-ttrack)*10);
    }

    // Tracking time statistics
    sort(vTimesTrack.begin(),vTimesTrack.end());
    float totaltime = 0;
    for(int ni=0; ni<nImages; ni++)
    {
        totaltime+=vTimesTrack[ni];
    }
    cout << "-------" << endl << endl;
    cout << "median tracking time: " << vTimesTrack[nImages/2] << endl;
    cout << "mean tracking time: " << totaltime/nImages << endl;

    // Save camera trajectory (在系统关闭前保存)
    std::cout << "\n正在保存轨迹文件..." << std::endl;
    try {
        string trajPath = "CameraTrajectory.txt";
        if(const char* exportDir = std::getenv("MSF_EXPORT_DIR"))
        {
            if(*exportDir)
                trajPath = string(exportDir) + "/CameraTrajectory.txt";
        }
        SLAM.SaveTrajectoryTUM(trajPath);
        std::cout << "✅ 相机轨迹已保存到 CameraTrajectory.txt" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "❌ 相机轨迹保存失败: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "❌ 相机轨迹保存异常" << std::endl;
    }

    try {
        string kfPath = "KeyFrameTrajectory.txt";
        if(const char* exportDir = std::getenv("MSF_EXPORT_DIR"))
        {
            if(*exportDir)
                kfPath = string(exportDir) + "/KeyFrameTrajectory.txt";
        }
        SLAM.SaveKeyFrameTrajectoryTUM(kfPath);
        std::cout << "✅ 关键帧轨迹已保存到 KeyFrameTrajectory.txt" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "❌ 关键帧轨迹保存失败: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "❌ 关键帧轨迹保存异常" << std::endl;
    }

    // Stop all threads (在轨迹保存后关闭系统)
    std::cout << "\n正在关闭系统..." << std::endl;
    try {
        SLAM.Shutdown();
        std::cout << "✅ 系统关闭完成" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "⚠️  系统关闭异常: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "⚠️  系统关闭发生未知异常" << std::endl;
    }

    return 0;
}

void LoadImages(const string &strAssociationFilename, vector<string> &vstrImageFilenamesRGB,
                vector<string> &vstrImageFilenamesD, vector<double> &vTimestamps,
                vector<string> &vRgbTimestamps, vector<string> &vDepthTimestamps)
{
    ifstream fAssociation;
    fAssociation.open(strAssociationFilename.c_str());
    while(!fAssociation.eof())
    {
        string s;
        getline(fAssociation,s);
        // Skip comment lines and blank lines
        if(s.empty() || s[0] == '#')
            continue;
        {
            stringstream ss;
            ss << s;
            string rgbTs, sRGB, depthTs, sD;
            ss >> rgbTs;
            if(rgbTs.empty() || rgbTs[0] == '#') continue;
            ss >> sRGB;
            if(sRGB.empty()) continue;
            ss >> depthTs;
            ss >> sD;
            if(sD.empty()) continue;
            vRgbTimestamps.push_back(rgbTs);
            vDepthTimestamps.push_back(depthTs);
            vTimestamps.push_back(std::stod(rgbTs));
            vstrImageFilenamesRGB.push_back(sRGB);
            vstrImageFilenamesD.push_back(sD);
        }
    }
}
