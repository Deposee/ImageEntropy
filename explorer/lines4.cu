extern "C" {
__device__ bool match4(const unsigned char* a,int i,int j,int t) {
    for(int c=0;c<3;c++)if(abs((int)a[3*i+c]-(int)a[3*j+c])>t)return false;return true;
}
__device__ int bin4(int n){if(n<=64)return n-1;int l=0;while(n>1){l++;n>>=1;}return 64+l-6;}
__global__ void parallel_runs(const unsigned char* rgb,unsigned long long* status,int h,int w,int tolerance,int vertical) {
    __shared__ unsigned int bins[96];__shared__ unsigned long long best[256];
    int lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane,n=h*w;
    if(lane<96)bins[lane]=0;best[lane]=0;__syncthreads();
    int run=0,step=vertical?w:1;
    if(i<n){
        int coordinate=vertical?i/w:i%w;
        if(coordinate==0 || !match4(rgb,i,i-step,tolerance)) {
            run=1;int length=vertical?h:w;
            while(coordinate+run<length && match4(rgb,i+(run-1)*step,i+run*step,tolerance))run++;
            if(run>4)atomicAdd(bins+bin4(run),1U);
            best[lane]=((unsigned long long)run<<32)|(unsigned int)(n-1-i);
        }
    }
    for(int k=1;k<=4;k++) {
        unsigned int mask=__ballot_sync(0xffffffff,run==k);
        if((lane&31)==0 && mask)atomicAdd(bins+k-1,(unsigned int)__popc(mask));
    }
    __syncthreads();
    for(int step=128;step;step>>=1){if(lane<step && best[lane+step]>best[lane])best[lane]=best[lane+step];__syncthreads();}
    if(lane<96 && bins[lane])atomicAdd(status+99+vertical*96+lane,(unsigned long long)bins[lane]);
    if(lane==0)atomicMax(status+291+vertical,best[0]);
}
}
