#pragma once
// Included by one exercise per executable. Keep the oracle independent from the kernel.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define GPU(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(rc)); exit(2); } } while(0)
struct Shape { int m,n,k; };
using Vec = std::vector<float>;
struct Example {
    Shape s;
    Vec a,b,c,ref;
    std::vector<int> page;
};
struct Args {
    const float *a,*b,*c;
    const int* page;
    float* out;
    int m,n,k;
};
void launch(Args x);
constexpr int ps=16;

inline Example example(Shape s) {
    auto [m,n,k]=s;
    Example v{s};
    std::mt19937 rng(19+m*3+n);
    auto data=[&](int size) {
        Vec r(size);
        for(auto& a:r) a=std::uniform_real_distribution<float>(-1,1)(rng);
        return r;
    };
    v.a=data(m*n); v.b=data(m*n); v.c=data(1); v.page={0};
    auto& y=v.ref;
    if (TASK==0 || TASK==1) {
        y.resize(m*n);
        for(int i=0;i<m*n;++i) y[i]=TASK==0?v.a[i]+v.b[i]:std::max(0.f,v.a[i]+v.b[i]);
    } else if (TASK==2) {
        y.resize(m);
        for(int i=0;i<m;++i) {
            double t=0;
            for(int j=0;j<n;++j)t+=v.a[i*n+j];
            y[i]=t;
        }
    } else if (TASK==3) {
        y.resize(n*m);
        for(int i=0;i<m;++i)for(int j=0;j<n;++j)y[j*m+i]=v.a[i*n+j];
    } else if (TASK==4) {
        v.c=data(n); y.resize(m*n);
        for(int i=0;i<m;++i) {
            double ss=0;
            for(int j=0;j<n;++j){double a=v.a[i*n+j]+v.b[i*n+j];ss+=a*a;}
            for(int j=0;j<n;++j)y[i*n+j]=(v.a[i*n+j]+v.b[i*n+j])*v.c[j]/std::sqrt(ss/n+1e-5);
        }
    } else if (TASK==5) {
        y.resize(m*n);
        for(int i=0;i<m;++i) {
            for(int j=0;j<n;++j)v.a[i*n+j]+=i%2?1000.f:-1000.f;
            auto p=v.a.begin()+i*n;
            double mx=*std::max_element(p,p+n),den=0;
            for(int j=0;j<n;++j)den+=std::exp(p[j]-mx);
            for(int j=0;j<n;++j)y[i*n+j]=std::exp(p[j]-mx)/den;
        }
    } else if (TASK==6) {
        v.a=data(m*k); v.b=data(k*n); y.resize(m*n);
        for(int i=0;i<m;++i)for(int j=0;j<n;++j) {
            double t=0;
            for(int z=0;z<k;++z)t+=double(v.a[i*k+z])*v.b[z*n+j];
            y[i*n+j]=t;
        }
    } else {
        // Dense causal attention or paged single-request GQA with two KV heads.
        int pages=(n+ps-1)/ps;
        bool paged=TASK==8;
        int rows=paged?pages*ps*2:n;
        v.page.resize(pages);
        for(int i=0;i<pages;++i)v.page[i]=pages-1-i;
        v.a=data(m*k); v.b=data(rows*k); v.c=data(rows*k); y.resize(m*k);
        for(int i=0;i<m;++i) {
            auto row=[&](int j){return paged?(v.page[j/ps]*ps+j%ps)*2+i/4:j;};
            int len=paged?n:std::min(i+1,n);
            std::vector<double> p(len);
            for(int j=0;j<len;++j) {
                for(int z=0;z<k;++z)p[j]+=double(v.a[i*k+z])*v.b[row(j)*k+z];
                p[j]/=std::sqrt(double(k));
            }
            double mx=*std::max_element(p.begin(),p.end()),sum=0;
            for(auto& t:p){t=std::exp(t-mx);sum+=t;}
            for(int z=0;z<k;++z){
                double t=0;
                for(int j=0;j<len;++j)t+=p[j]*v.c[row(j)*k+z];
                y[i*k+z]=t/sum;
            }
        }
    }
    return v;
}

template<class T> struct Buffer {
    T* p;
    explicit Buffer(const std::vector<T>& v) {
        GPU(cudaMalloc(&p,v.size()*sizeof(T)));
        GPU(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer(){cudaFree(p);}
};

int main(int argc,char** argv) {
    bool show=argc==2 && std::string(argv[1])=="--reference";
    std::vector<Shape> cases={{1,1,1},{3,17,7},{32,64,32},{67,129,65},{7,1031,16}};
    if (TASK==7) cases={{1,5,64},{19,7,64},{64,64,64},{70,127,64}};
    if (TASK==8) cases={{8,1,64},{8,17,64},{8,64,64},{8,2053,64}};
    for(auto s:cases) {
        auto v=example(s);
        auto [m,n,k]=s;
        printf("M=%d N=%d K=%d   %zu outputs   ref[0]=%.6g   ",m,n,k,v.ref.size(),v.ref[0]);
        if(show){puts("CPU");continue;}
        if(!READY){puts("TODO: implement the kernel and set READY to 1");return 77;}
        Buffer<float> a(v.a),b(v.b),c(v.c);
        Buffer<int> page(v.page);
        Vec host(v.ref.size()+64,NAN);
        Buffer<float> out(host);
        Args x{a.p,b.p,c.p,page.p,out.p+32,m,n,k};
        launch(x);
        GPU(cudaGetLastError());
        GPU(cudaDeviceSynchronize());
        GPU(cudaMemcpy(host.data(),out.p,host.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(int i=0;i<32;++i)if(!std::isnan(host[i])||!std::isnan(host[host.size()-1-i])){
            puts("FAIL guard modified");return 1;
        }
        float worst=0;
        for(size_t i=0;i<v.ref.size();++i){
            float y=host[i+32],err=std::abs(y-v.ref[i]);
            if(!std::isfinite(y)||err>2e-4f+2e-4f*std::abs(v.ref[i])){
                printf("FAIL index=%zu got=%.8g expected=%.8g\n",i,y,v.ref[i]);return 1;
            }
            worst=std::max(worst,err);
        }
        printf("PASS max_abs=%.3g\n",worst);
    }
}
