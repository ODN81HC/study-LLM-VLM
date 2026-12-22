#include <iostream>
#include <fstream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include "yolo_stream_pipeline.hpp"


int main()
{
    constexpr int esc_key = 27;
    cv::VideoCapture cap_vlm(4);

    int width_cap = 0;
    int height_cap = 0;

    if (!cap_vlm.isOpened())
    {
        std::cerr << "Cannot open webcam camera!";
        return 1;
    }
    else
    {
        width_cap = static_cast<int>(cap_vlm.get(cv::CAP_PROP_FRAME_WIDTH));
        height_cap = static_cast<int>(cap_vlm.get(cv::CAP_PROP_FRAME_HEIGHT));
    }

    std::string yolo_world_path = "/home/tonan/study/cpp_study/study-LLM-VLM/models/yoloworld.engine";
    vision::YoloStreamPipeline camera_stream_pipeline(width_cap, height_cap, yolo_world_path);

    std::string classes_file_path = "/home/tonan/study/cpp_study/study-LLM-VLM/classes.txt";
    std::string class_name;
    std::vector<std::string> class_names;
    std::ifstream class_file(classes_file_path);
    // Get classes and store them in a vector
    if (class_file.is_open())
    {
        while (getline(class_file, class_name))
        {
            if (!class_name.empty())
            {
                class_names.push_back(class_name);
            }
        }
    }
    else
    {
        std::cerr << "Cannot open " << classes_file_path;
        return 1;
    }
    
    // Run and process
    cv::Mat frame;
    while (cap_vlm.read(frame))
    {
        camera_stream_pipeline.submit_async(frame);
        std::vector<vision::Detection> detections = camera_stream_pipeline.sync_and_get_detections();

        for (auto det : detections)
        {
            // Write the detection to OpenCV
            cv::rectangle(frame, cv::Point(det.x1, det.y1), cv::Point(det.x2, det.y2), cv::Scalar(125, 125, 0), 2);
            if (det.class_id < class_names.size())
            {
                cv::putText(frame, class_names[det.class_id] + ": " + std::to_string(det.score), cv::Point(det.x1, std::max(20, static_cast<int>(det.y1) - 5)), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(125, 125, 0), 2, cv::LINE_AA);
            }
        }
        cv::putText(frame, cv::format("%.4f ms", camera_stream_pipeline.lastGPUTimeMs()), cv::Point(0, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(125, 125, 0), 2, cv::LINE_AA);

        cv::imshow("YOLO stream", frame);
        
        if (cv::waitKey(1) == esc_key)
        {
            break;
        }
    }

    return 0;
}