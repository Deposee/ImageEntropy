// Additional observation only. The original Philox and four-neighbour union-find are unchanged.
extern "C" {
__device__ int hist_bin(int n) {if(n<=64)return n-1;int l=0;while(n>1){n>>=1;l++;}return 64+l-6;}
// status: eligible, point_count, matching_edges, 96 component bins, 192 line bins, 2 line maxima.
__global__ void compact(const int* counts,int* slots,int* roots,unsigned long long* f,
                        unsigned long long* status,const unsigned long long* edges,
                        int n,int w,int h,int minimum,int capacity,int max_points,int first,int last,int histogram) {
    __shared__ unsigned int bins[96];
    if(threadIdx.x<96)bins[threadIdx.x]=0;
    __syncthreads();
    int r=first+blockIdx.x*blockDim.x+threadIdx.x;
    if(r==first)status[2]=edges[0];
    if(r<last && r<n && counts[r]>0) {
        int area=counts[r];if(histogram)atomicAdd(bins+hist_bin(area),1U);
        if(area>=minimum) {
            unsigned long long k=atomicAdd(status,1ULL);
            if(k<(unsigned int)capacity) {
                slots[r]=(int)k;roots[k]=r;
                unsigned long long* a=f+30*k;
                for(int j=0;j<30;j++)a[j]=0;
                a[0]=area;a[1]=w;a[3]=h;
                a[12]=a[13]=a[14]=255;a[29]=r;
                a[27]=area<=max_points?atomicAdd(status+1,(unsigned long long)area):0xffffffffffffffffULL;
            }
        }
    }
    __syncthreads();
    if(histogram && threadIdx.x<96 && bins[threadIdx.x])atomicAdd(status+3+threadIdx.x,(unsigned long long)bins[threadIdx.x]);
}
__global__ void features(const unsigned char* rgb,const int* labels,const int* slots,
                         unsigned long long* f,unsigned int* points,int n,int w,int h) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int root=labels[i],s=slots[root];if(s<0)return;
    unsigned long long* a=f+30*(unsigned long long)s;
    unsigned long long x=i%w,y=i/w;
    atomicMin(a+1,x);atomicMax(a+2,x);atomicMin(a+3,y);atomicMax(a+4,y);
    atomicAdd(a+5,x);atomicAdd(a+6,y);atomicAdd(a+7,x*x);atomicAdd(a+8,y*y);atomicAdd(a+9,x*y);
    int perimeter=(x==0 || labels[i-1]!=root)+(x==w-1 || labels[i+1]!=root)+
                  (y==0 || labels[i-w]!=root)+(y==h-1 || labels[i+w]!=root);
    atomicAdd(a+10,(unsigned long long)perimeter);if(perimeter)atomicAdd(a+11,1ULL);
    for(int c=0;c<3;c++) {unsigned long long v=rgb[3*i+c];atomicMin(a+12+c,v);atomicMax(a+15+c,v);atomicAdd(a+18+c,v);atomicAdd(a+21+c,v*v);}
    int neighbors[2]={x<w-1?i+1:-1,y<h-1?i+w:-1};
    for(int j=0;j<2;j++) if(neighbors[j]>=0 && labels[neighbors[j]]==root) {
        unsigned long long sum=0,m=0;for(int c=0;c<3;c++){int d=abs((int)rgb[3*i+c]-(int)rgb[3*neighbors[j]+c]);sum+=d;m=m>(unsigned int)d?m:d;}
        atomicAdd(a+24,sum);atomicAdd(a+25,1ULL);atomicMax(a+26,m);
    }
    if(a[27]!=0xffffffffffffffffULL) {unsigned long long j=atomicAdd(a+28,1ULL);points[a[27]+j]=i;}
}
__global__ void packet(const unsigned long long* f,const unsigned int* points,const unsigned long long* status,
                       unsigned long long* out,int capacity) {
    unsigned long long k=status[0]<(unsigned int)capacity?status[0]:capacity;
    unsigned long long id=blockDim.x*(unsigned long long)blockIdx.x+threadIdx.x;
    for(unsigned long long j=id;j<30*k;j+=blockDim.x*(unsigned long long)gridDim.x)out[j]=f[j];
    for(unsigned long long j=id;j<status[1];j+=blockDim.x*(unsigned long long)gridDim.x)out[30*k+j]=points[j];
}
__device__ bool near_rgb(const unsigned char* a,int i,int j,int t) {
    for(int c=0;c<3;c++)if(abs((int)a[3*i+c]-(int)a[3*j+c])>t)return false;return true;
}
__global__ void line_distribution(const unsigned char* a,unsigned long long* status,int h,int w,int t) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=h+w)return;
    bool horizontal=index<h;int length=horizontal?w:h,step=horizontal?1:w;
    int start=horizontal?index*w:index-h,run=1,origin=start,best=0,best_origin=start;unsigned int small[4]={0,0,0,0};
    int base=99+(horizontal?0:96);
    for(int j=1;j<=length;j++) {
        int p=start+j*step;
        if(j<length && near_rgb(a,p,p-step,t)){run++;continue;}
        if(run<=4)small[run-1]++;else atomicAdd(status+base+hist_bin(run),1ULL);
        if(run>best){best=run;best_origin=origin;}
        origin=p;run=1;
    }
    for(int j=0;j<4;j++)if(small[j])atomicAdd(status+base+j,(unsigned long long)small[j]);
    atomicMax(status+(horizontal?291:292),((unsigned long long)best<<32)|(unsigned int)(h*w-1-best_origin));
}
__global__ void merge_packets(const unsigned long long* addresses,const unsigned long long* status,
                              unsigned long long* out,int tolerances,int capacity) {
    unsigned long long id=blockDim.x*(unsigned long long)blockIdx.x+threadIdx.x,offset=0;
    for(int t=0;t<tolerances;t++) {
        const unsigned long long* s=status+293*t;
        unsigned long long count=(s[0]<(unsigned int)capacity?s[0]:capacity)*30+s[1];
        const unsigned long long* packet=(const unsigned long long*)addresses[t];
        for(unsigned long long j=id;j<count;j+=blockDim.x*(unsigned long long)gridDim.x)out[offset+j]=packet[j];
        offset+=count;
    }
}
}
