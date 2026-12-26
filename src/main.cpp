#include "laspi.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Pixel = uint16_t;

cv::Mat readImage(const fs::path& path, int type) {
    cv::Mat image=cv::imread(path.string(),cv::IMREAD_UNCHANGED);
    if (image.empty() || image.type()!=type)
        throw std::runtime_error("Missing image or unexpected format: "+path.string());
    return image;
}

void writeImage(const fs::path& path, const cv::Mat& image) {
    if (!cv::imwrite(path.string(),image,{cv::IMWRITE_PNG_COMPRESSION,1}))
        throw std::runtime_error("Could not write "+path.string());
}

// KITTI 2012 devkit, io_disp.h. Fill only the evaluation copy.
cv::Mat backgroundFill(const cv::Mat& raw) {
    cv::Mat out=raw.clone();
    for (int y=0;y<out.rows;++y) {
        auto* row=out.ptr<Pixel>(y);
        int last=-1;
        for (int x=0;x<out.cols;++x) {
            if (!row[x]) continue;
            Pixel value=last<0 ? row[x] : std::min(row[x],row[last]);
            std::fill(row+last+1,row+x,value);
            last=x;
        }
        if (last>=0) std::fill(row+last+1,row+out.cols,row[last]);
    }
    for (int x=0;x<out.cols;++x) {
        int top=0, bottom=out.rows-1;
        while (top<out.rows && !out.at<Pixel>(top,x)) ++top;
        if (top==out.rows) continue;
        while (!out.at<Pixel>(bottom,x)) --bottom;
        for (int y=0;y<top;++y) out.at<Pixel>(y,x)=out.at<Pixel>(top,x);
        for (int y=bottom+1;y<out.rows;++y) out.at<Pixel>(y,x)=out.at<Pixel>(bottom,x);
    }
    return out;
}

struct Metrics {
    double coverage=0, mae=0, rawMae=0;
    std::array<double,4> errors{};
    void add(const cv::Mat& gt, const cv::Mat& raw, const cv::Mat& filled) {
        CV_Assert(gt.size()==raw.size());
        int total=0, valid=0;
        double sum=0,rawSum=0;
        std::array<int,4> bad{};
        for (int y=0;y<gt.rows;++y) {
            auto* g=gt.ptr<Pixel>(y);
            auto* r=raw.ptr<Pixel>(y);
            auto* f=filled.ptr<Pixel>(y);
            for (int x=0;x<gt.cols;++x) {
                if (!g[x]) continue;
                ++total;
                const int e=std::abs(int(g[x])-int(f[x]));
                sum+=e;
                if (r[x]) { ++valid; rawSum+=e; }
                for (int i=0;i<4;++i) bad[i]+=e>(i+2)*256;
            }
        }
        if (!total || !valid) throw std::runtime_error("No valid evaluation pixels");
        coverage+=100.0*valid/total;
        mae+=sum/(256*total);
        rawMae+=rawSum/(256*valid);
        for (int i=0;i<4;++i) errors[i]+=100.0*bad[i]/total;
    }
    void print(std::ostream& stream,int n) const {
        stream<<coverage/n<<','<<rawMae/n<<','<<mae/n;
        for (double e:errors) stream<<','<<e/n;
    }
};

cv::Mat colour(const cv::Mat& image, double scale) {
    cv::Mat display;
    image.convertTo(display,CV_8U,scale);
    cv::applyColorMap(display,display,cv::COLORMAP_JET);
    display.setTo(cv::Scalar(0,0,0),image==0);
    return display;
}

void preview(const fs::path& folder,const std::string& name,const cv::Mat& left,
             const cv::Mat& right,const laspi::Result& result,const cv::Mat& gt,
             const cv::Mat& filled, bool enhanced) {
    cv::Mat error;
    cv::absdiff(filled,gt,error);
    auto heat=colour(error,255.0/(256*10));
    heat.setTo(cv::Scalar(128,0,0),error==0);
    heat.setTo(cv::Scalar(0,0,0),gt==0);
    cv::Mat points;
    cv::cvtColor(left,points,cv::COLOR_GRAY2BGR);
    colour(result.supports,255.0/(256*64)).copyTo(points,result.supports>0);
    std::vector<cv::Mat> panels;
    cv::Mat l,r;
    cv::cvtColor(left,l,cv::COLOR_GRAY2BGR);
    cv::cvtColor(right,r,cv::COLOR_GRAY2BGR);
    panels={l,r,points,colour(result.disparity,255.0/(256*64)),colour(gt,255.0/(256*64)),heat};
    const char* labels[]={"Left","Right","Support points",enhanced ? "Enhanced disparity (0-64 px)" : "LASPI disparity (0-64 px)",
                          "Ground truth (0-64 px)","Absolute error (0-10 px)"};
    for (int i=0;i<6;++i) {
        cv::copyMakeBorder(panels[i],panels[i],34,0,0,0,cv::BORDER_CONSTANT);
        cv::putText(panels[i],labels[i],{12,24},cv::FONT_HERSHEY_SIMPLEX,.65,{255,255,255},1,cv::LINE_AA);
    }
    cv::Mat top,mid,bottom,sheet;
    cv::hconcat(panels[0],panels[1],top);
    cv::hconcat(panels[2],panels[3],mid);
    cv::hconcat(panels[4],panels[5],bottom);
    cv::vconcat(std::vector<cv::Mat>{top,mid,bottom},sheet);
    writeImage(folder/name,sheet);
}

int main(int argc,char** argv) try {
    if (argc<3 || argc>6 || (argc==6 && std::string(argv[5])!="enhanced")) {
        std::cerr<<"Usage: LASPI TRAINING_DIR OUTPUT_DIR [pairs=194] [threads=4] [enhanced]\n";
        return 2;
    }
    const fs::path root=argv[1],out=argv[2];
    const int count=argc>3?std::stoi(argv[3]):194;
    const int threads=argc>4?std::stoi(argv[4]):4;
    if (count<1 || count>194 || threads<1) return 2;
    cv::setNumThreads(threads);
    for (auto name:{"disparity","supports","preview"}) fs::create_directories(out/name);
    std::ofstream csv(out/"metrics.csv");
    csv.exceptions(std::ios::badbit|std::ios::failbit);
    csv<<"pair,ms,match_ms,refine_ms,interpolate_ms,candidates,matched,retained";
    for (const char* prefix:{"noc","all"}) for (const char* key:{"coverage","raw_mae","mae","bad2","bad3","bad4","bad5"})
        csv<<','<<prefix<<'_'<<key;
    csv<<'\n'<<std::fixed<<std::setprecision(6);
    Metrics totals[2];
    std::vector<double> times;
    for (int i=0;i<count;++i) {
        auto file=cv::format("%06d_10.png",i);
        auto left=readImage(root/"image_0"/file,CV_8UC1);
        auto right=readImage(root/"image_1"/file,CV_8UC1);
        auto noc=readImage(root/"disp_noc"/file,CV_16UC1);
        auto all=readImage(root/"disp_occ"/file,CV_16UC1);
        auto start=std::chrono::steady_clock::now();
        auto result=argc==6 ? laspi::estimateEnhanced(left,right) : laspi::estimate(left,right);
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        times.push_back(ms);
        auto filled=backgroundFill(result.disparity);
        csv<<file<<','<<ms<<','<<result.matchMs<<','<<result.refineMs<<','<<result.interpolateMs
           <<','<<result.candidates<<','<<result.matched<<','<<result.retained;
        for (int m=0;m<2;++m) {
            Metrics single;
            auto& gt=m?all:noc;
            single.add(gt,result.disparity,filled);
            totals[m].add(gt,result.disparity,filled);
            csv<<',';
            single.print(csv,1);
        }
        csv<<'\n';
        writeImage(out/"disparity"/file,result.disparity);
        writeImage(out/"supports"/file,result.supports);
        if (i==0 || i==25 || i==99 || i==193)
            preview(out/"preview",file,left,right,result,all,filled,argc==6);
        if ((i+1)%10==0 || i+1==count) std::cout<<"Processed "<<i+1<<'/'<<count<<std::endl;
    }
    std::sort(times.begin(),times.end());
    double sum=0;
    for (auto ms:times) sum+=ms;
    std::ofstream report(out/"summary.txt");
    report.exceptions(std::ios::badbit|std::ios::failbit);
    report<<std::fixed<<std::setprecision(4)<<"OpenCV "<<CV_VERSION<<" | "<<threads<<" threads | "<<count<<" pairs\n";
    report<<"Mean ms: "<<sum/count<<" | Median ms: "<<(times[count/2]+times[(count-1)/2])/2
          <<" | P95 ms: "<<times[(95*count+99)/100-1]<<" | pairs/s: "<<1000*count/sum<<'\n';
    report<<"Mask,coverage %,raw MAE px,filled MAE px,>2 px %,>3 px %,>4 px %,>5 px %\n";
    for (int m=0;m<2;++m) {
        report<<(m?"All,":"Noc,");
        totals[m].print(report,count);
        report<<'\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
