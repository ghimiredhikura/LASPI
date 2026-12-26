#include "laspi.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/ximgproc/edge_filter.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <climits>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace laspi {
namespace {
constexpr int step = 4, border = 5, radius = 40;
constexpr int padding = radius / step;
using Clock = std::chrono::steady_clock;
using Descriptor = std::array<unsigned char,64>;

struct Gradients {
    cv::Mat dx, dy;
    explicit Gradients(const cv::Mat& image) {
        cv::Sobel(image, dx, CV_8U, 1, 0, 3, 0.25, 128);
        cv::Sobel(image, dy, CV_8U, 0, 1, 3, 0.25, 128);
    }

    void describeRow(int y, std::vector<Descriptor>& row) const {
        // Figure 6. The central horizontal derivative has twice the weight.
        static constexpr int vertical[][2] = {
            {0,-2},{-2,-1},{0,-1},{2,-1},{-1,0},{0,0},
            {0,0},{1,0},{-2,1},{0,1},{2,1},{0,2}
        };
        static constexpr int horizontal[][2] = {{0,-1},{-1,0},{1,0},{0,1}};
        const int stride = int(dx.step);
        for (int x=border; x<dx.cols-border; ++x) {
            auto* dst = row[x].data();
            for (int oy : {-2,2}) for (int ox : {-2,2}) {
                auto* a = dx.ptr<unsigned char>(y+oy)+x+ox;
                auto* b = dy.ptr<unsigned char>(y+oy)+x+ox;
                for (auto& p : vertical) *dst++ = a[p[1]*stride+p[0]];
                for (auto& p : horizontal) *dst++ = b[p[1]*stride+p[0]];
            }
        }
    }
};

int cost(const Descriptor& a, const Descriptor& b) {
#if defined(__aarch64__)
    uint16x8_t sum = vdupq_n_u16(0);
    for (int i=0;i<64;i+=16) {
        auto diff = vabdq_u8(vld1q_u8(a.data()+i),vld1q_u8(b.data()+i));
        sum = vpadalq_u8(sum,diff);
    }
    return vaddvq_u16(sum);
#elif defined(_M_X64) || defined(__SSE2__)
    __m128i sum = _mm_setzero_si128();
    for (int i=0;i<64;i+=16) {
        auto u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.data()+i));
        auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data()+i));
        sum = _mm_add_epi32(sum,_mm_sad_epu8(u,v));
    }
    return _mm_cvtsi128_si32(_mm_add_epi32(sum,_mm_srli_si128(sum,8)));
#else
    int sum=0;
    for (int i=0;i<64;++i) sum+=std::abs(int(a[i])-b[i]);
    return sum;
#endif
}

int match(const Descriptor& query, const std::vector<Descriptor>& row,
          int x, int direction, int limit) {
    int best=INT_MAX, second=INT_MAX, disparity=-1;
    for (int d=0;d<=limit;++d) {
        int c=cost(query,row[x+direction*d]);
        if (c<best) {
            second=best;
            best=c;
            disparity=d;
        } else if (c<second) second=c;
    }
    // Reject ties and ambiguous matches, including flat patches.
    return second!=INT_MAX && second>0 && best*100<=second*95 ? disparity : -1;
}

cv::Mat matchGrid(const cv::Mat& left, const cv::Mat& right, int maxD) {
    Gradients l(left),r(right);
    cv::Mat grid((left.rows+step-1)/step,(left.cols+step-1)/step,CV_16S,cv::Scalar(-1));
    cv::parallel_for_(cv::Range(0,grid.rows),[&](const cv::Range& rows) {
        std::vector<Descriptor> a(left.cols), b(left.cols);
        for (int gy=rows.start;gy<rows.end;++gy) {
            int y=gy*step;
            if (y<border || y>=left.rows-border) continue;
            l.describeRow(y,a);
            r.describeRow(y,b);
            auto* dst=grid.ptr<short>(gy);
            for (int gx=0;gx<grid.cols;++gx) {
                int x=gx*step;
                if (x<border || x>=left.cols-border) continue;
                int d=match(a[x],b,x,-1,std::min(maxD,x-border));
                if (d<0) continue;
                int reverse=match(b[x-d],a,x-d,1,std::min(maxD,left.cols-border-1-x+d));
                if (reverse<0 || std::abs(d-reverse)>=2) continue;
                dst[gx]=short(d);
            }
        }
    });
    return grid;
}

void refine(cv::Mat& grid) {
    // A 40-pixel window spans ten grid positions. Apply each rejection
    // immediately, in raster order, as described in Section 3.2.2.
    for (int y=0;y<grid.rows;++y) for (int x=0;x<grid.cols;++x) {
        short& d=grid.at<short>(y,x);
        if (d<0) continue;
        int count=0;
        for (int v=std::max(0,y-5);v<std::min(grid.rows,y+5) && count<5;++v) {
            auto* row=grid.ptr<short>(v);
            for (int u=std::max(0,x-5);u<std::min(grid.cols,x+5);++u) {
                if (row[u]>=0 && std::abs(row[u]-d)<5 && ++count==5) break;
            }
        }
        if (count<5) d=-1;
    }
}

struct Offset {
    int x,y,squared;
    int weight;
};
using Quadrants = std::array<std::vector<Offset>,4>;
const auto& neighbourhoods() {
    static const auto lookup=[] {
        std::array<Quadrants,step*step> result;
        for (int py=0;py<step;++py) for (int px=0;px<step;++px) {
            auto& quadrants=result[py*step+px];
            for (int v=-padding;v<=padding;++v) for (int u=-padding;u<=padding;++u) {
                int dx=u*step-px,dy=v*step-py;
                if (dx < -radius || dx>=radius || dy < -radius || dy>=radius) continue;
                int sq=dx*dx+dy*dy;
                if (sq) quadrants[(dx>=0)+2*(dy>=0)].push_back({u,v,sq,cvRound(65536/std::sqrt(double(sq)))});
            }
            for (auto& q:quadrants) std::stable_sort(q.begin(),q.end(),
                [](const Offset& a,const Offset& b){return a.squared<b.squared;});
        }
        return result;
    }();
    return lookup;
}

cv::Mat interpolate(const cv::Mat& grid, cv::Size size) {
    cv::Mat padded;
    cv::copyMakeBorder(grid,padded,padding,padding,padding,padding,cv::BORDER_CONSTANT,cv::Scalar(-1));
    auto& lookup=neighbourhoods();
    cv::Mat dense(size,CV_16U);
    cv::parallel_for_(cv::Range(0,size.height),[&](const cv::Range& rows) {
        for (int y=rows.start;y<rows.end;++y) {
            auto* dst=dense.ptr<uint16_t>(y);
            auto* origin=padded.ptr<short>(y/step+padding)+padding;
            for (int x=0;x<size.width;++x) {
                auto* center=origin+x/step;
                if (x%step==0 && y%step==0 && *center>=0) {
                    dst[x]=uint16_t(std::max(1,int(*center)*256));
                    continue;
                }
                int64_t sum=0, weights=0;
                for (const auto& q:lookup[(y%step)*step+x%step]) {
                    for (const auto& o:q) {
                        short d=center[o.y*int(padded.step1())+o.x];
                        if (d>=0) {
                            sum+=d*o.weight;
                            weights+=o.weight;
                            break;
                        }
                    }
                }
                dst[x]=weights>0 ? uint16_t(std::max<int64_t>(1,(256*sum+weights/2)/weights)) : 0;
            }
        }
    });
    return dense;
}
}

static Result run(const cv::Mat& left, const cv::Mat& right, int maxDisparity, bool enhanced) {
    CV_Assert(left.size()==right.size() && left.type()==CV_8UC1 && right.type()==CV_8UC1);
    CV_Assert(left.rows>=16 && left.cols>=16 && maxDisparity>0 && maxDisparity<=254);
    Result result;
    auto start=Clock::now();
    auto grid=matchGrid(left,right,maxDisparity);
    auto elapsed=[&] {
        auto end=Clock::now();
        double ms=std::chrono::duration<double,std::milli>(end-start).count();
        start=end;
        return ms;
    };
    result.matchMs=elapsed();
    result.candidates=static_cast<int>(grid.total());
    result.matched=cv::countNonZero(grid>=0);
    refine(grid);
    result.retained=cv::countNonZero(grid>=0);
    result.supports=cv::Mat::zeros(left.size(),CV_16U);
    for (int y=0;y<grid.rows;++y) for (int x=0;x<grid.cols;++x) {
        int d=grid.at<short>(y,x);
        if (d>=0) result.supports.at<uint16_t>(y*step,x*step)=uint16_t(std::max(1,d*256));
    }
    result.refineMs=elapsed();
    auto dense=interpolate(grid,left.size());
    cv::medianBlur(dense,result.disparity,5);
    if (enhanced) {
        // Use the support distribution to bound the dense search in ambiguous texture.
        std::array<int,255> histogram{};
        for (int y=0;y<grid.rows;++y) {
            for (int x=0;x<grid.cols;++x) {
                int d=grid.at<short>(y,x);
                if (d>=0) ++histogram[d];
            }
        }
        int upper=0, count=0;
        while (upper<maxDisparity && count<result.retained*0.98)
            count+=histogram[upper++];
        const int search=std::max(64,((upper+23)/16)*16);
        const int limit=std::min({search,maxDisparity,left.cols-8})/16*16;
        if (limit>=16) {
            auto stereo=cv::StereoSGBM::create(0,limit,5,200,800,1,31,10,80,2,cv::StereoSGBM::MODE_SGBM_3WAY);
            cv::Mat matches;
            stereo->compute(left,right,matches);
            matches.convertTo(matches,CV_16U,16);
            // Use LASPI to fill gaps in the dense stereo estimate.
            cv::Mat difference;
            cv::absdiff(matches,result.disparity,difference);
            cv::Mat valid=(matches>0) & ((result.disparity==0) | (difference<20*256));
            matches.copyTo(result.disparity,valid);
            cv::Mat refined,weights=result.disparity>0;
            result.disparity.convertTo(refined,CV_32F);
            weights.convertTo(weights,CV_32F,1.0/255);
            auto smoother=cv::ximgproc::createFastGlobalSmootherFilter(left,4,5);
            smoother->filter(refined,refined);
            smoother->filter(weights,weights);
            cv::divide(refined,weights,refined);
            refined.setTo(0,weights<0.001);
            refined.convertTo(result.disparity,CV_16U);
        }
    }
    result.interpolateMs=elapsed();
    return result;
}

Result estimate(const cv::Mat& left, const cv::Mat& right, int maxDisparity) {
    return run(left,right,maxDisparity,false);
}

Result estimateEnhanced(const cv::Mat& left, const cv::Mat& right, int maxDisparity) {
    return run(left,right,maxDisparity,true);
}
}
