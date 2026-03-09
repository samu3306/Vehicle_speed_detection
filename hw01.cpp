#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <sstream>
#include <chrono>

using namespace cv;
using namespace std;
using namespace std::chrono;

double difference(Point p1, Point p2) {
    return sqrt(pow(p2.x - p1.x, 2) + pow(p2.y - p1.y, 2));
}

int main() {
    // 讀入影片
    string videoPath = "cars.mp4"; 
    VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        cout << "Error!!!!" << endl;
        return -1;
    }
    Mat frame, prevFrame;
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    int frameCount = 0;
    int startFrame = -1; // 紀錄矩形框進入時的幀數
    Point startCenter; // 紀錄矩形框進入時的中心座標
    bool insideRange = false; // 確認矩形框在範圍內
    bool showSpeed = false; // 速度顯示
    steady_clock::time_point speedShownTime; // 紀錄速度顯示時間
    //讀入畫面
    cap >> prevFrame;
    cvtColor(prevFrame, prevFrame, COLOR_BGR2GRAY);
    //紀錄影片的FPS方便之後算速度
    double fps = cap.get(CAP_PROP_FPS);
    // 顯示速度的區域D
    Mat speedRegion = Mat::zeros(75, 500, CV_8UC3);

    while (true) {
        // 讀取下一幀畫面
        cap >> frame;
        if (frame.empty()) {
            break;
        }

        // 將畫面轉為灰階並做高斯模糊
        Mat gray;
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        GaussianBlur(gray, gray, Size(5, 5), 0);

        // 計算該畫面與前畫面差異
        Mat frameDiff;
        absdiff(gray, prevFrame, frameDiff);
        // 二值化處理
        threshold(frameDiff, frameDiff, 30, 255, THRESH_BINARY);
        // 將畫面做膨脹處理
        Mat dilated;
        Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));
        dilate(frameDiff, dilated, kernel);
        imshow("Dilated", dilated);
        // 利用膨脹後的圖片尋找輪廓

        findContours(dilated, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        // 將矩形框大小設計為700*500，並利用minArea限制出現的矩形。
        int minArea = 15000;
        int boxWidth = 700; // 矩形框宽度
        int boxHeight = 300; // 矩形框高度
        double distance;
        for (size_t i = 0; i < contours.size(); ++i) {
            double area = contourArea(contours[i]);
            if (area > minArea) {
                Rect rect = boundingRect(contours[i]);
                Point center(rect.x + rect.width / 2, rect.y + rect.height / 2);
                Rect boxRect(center.x - boxWidth / 2, center.y - boxHeight / 2, boxWidth, boxHeight);
                rectangle(frame, boxRect, Scalar(0, 255, 0), 3);
                // 判斷矩形框中心是否進入指定範圍且無重複進入
                if (!insideRange && center.x >= frame.cols / 4 && center.x < frame.cols/ 2) {
                    startFrame = frameCount; // 紀錄矩形框進入的幀數
                    startCenter = center; // 紀錄矩形框進入時的中心座標
                    insideRange = true; // 將狀態更新為進入範圍內
                }
                else if(insideRange&&center.x>frame.cols/2 && center.x<frame.cols*3/4) {
                    distance = difference(startCenter, center);
                    // 矩形框離開時範圍時，紀錄最後一次的中心座標和離開的幀數
                    cout << "Start frame: " << startFrame << "   End frame: " << frameCount << endl;
                    cout << "First position: (" << startCenter.x << ", " << startCenter.y << ")" << endl;
                    cout << "Last position: (" << center.x << ", " << center.y << ")" << endl;
                    cout << "Distance: " << distance << endl;

                    // 標上速度
                    double speed = (distance * 0.006) / (abs(startFrame - frameCount) / fps) * 18 / 5;
                    double mps = speed * 0.64;
                    speedRegion = Mat::zeros(75, 500, CV_8UC3); // 重置速度区域
                    if (mps < 35) {
                        stringstream ss;
                        ss << "Estimated Speed: " << speed << " km/h";
                        putText(speedRegion, ss.str(), Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.9, Scalar(255, 255, 255), 2);
                        speedShownTime = steady_clock::now();
                        showSpeed = true;
                        startFrame = -1; //重置起始幀數
                        insideRange = false; // 將矩形框狀態更新為不再範圍內
                    }
                }
            }
        }
        //限制速度顯示時間
        if (showSpeed) {
            auto currentTime = steady_clock::now();
            auto duration = duration_cast<seconds>(currentTime - speedShownTime).count();
            if (duration > 3) {
                speedRegion = Mat::zeros(75, 500, CV_8UC3); 
                showSpeed = false;
            }
        }

        prevFrame = gray.clone();

        // 將速度區域加在影片左上角
        Mat frameWithSpeed;
        frame.copyTo(frameWithSpeed);
        Mat speedRegionResized;
        resize(speedRegion, speedRegionResized, Size(), 1.0, 1.0); 
        Rect roi(Point(0, 0), speedRegionResized.size());
        speedRegionResized.copyTo(frameWithSpeed(roi));

        // 顯示結果
        imshow("Motion Detection", frameWithSpeed);

        
        if (waitKey(1) == 27) {
            break;
        }

        frameCount++;
    }

    cap.release();
    destroyAllWindows();

    return 0;
}

