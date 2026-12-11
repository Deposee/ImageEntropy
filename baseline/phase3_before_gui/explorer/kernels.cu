extern "C" {
__global__ void random_rgb(unsigned char* out, int bytes, int batch,
                           unsigned long long first, unsigned long long seed) {
    unsigned long long blocks=(bytes+15ULL)/16;
    unsigned long long k=blockIdx.x*(unsigned long long)blockDim.x+threadIdx.x;
    if(k>=blocks*batch) return;
    unsigned long long frame=first+k/blocks, offset=k%blocks;
    unsigned long long ctr=frame*blocks+offset;
    unsigned int a=(unsigned int)ctr,b=(unsigned int)(ctr>>32),c=0,d=0;
    unsigned int key0=(unsigned int)seed,key1=(unsigned int)(seed>>32);
    #pragma unroll
    for(int r=0;r<10;r++) {
        unsigned int lo0=0xD2511F53U*a,hi0=__umulhi(0xD2511F53U,a);
        unsigned int lo1=0xCD9E8D57U*c,hi1=__umulhi(0xCD9E8D57U,c);
        unsigned int na=hi1^b^key0,nc=hi0^d^key1;
        a=na;b=lo1;c=nc;d=lo0;
        key0+=0x9E3779B9U;key1+=0xBB67AE85U;
    }
    unsigned int words[4]={a,b,c,d};
    for(int j=0;j<16;j++) {
        unsigned long long byte=offset*16+j;
        if(byte<bytes) out[(k/blocks)*bytes+byte]=(words[j/4]>>(8*(j%4)))&255;
    }
}
__device__ int root(volatile int* p,int x) {
    while(p[x]!=x) x=p[x];
    return x;
}
__device__ void join(int* p,int x,int y) {
    while(true) {
        x=root(p,x);y=root(p,y);
        if(x==y) return;
        int hi=x>y?x:y,lo=x>y?y:x;
        if(atomicCAS(p+hi,hi,lo)==hi) return;
    }
}
__device__ bool similar(const unsigned char* a,int i,int j,int t) {
    for(int c=0;c<3;c++) if(abs((int)a[3*i+c]-(int)a[3*j+c])>t) return false;
    return true;
}
__global__ void initialize(int* p,int* count,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) {p[i]=i;count[i]=0;}
}
__global__ void connect(const unsigned char* a,int* p,int h,int w,int t,unsigned long long* matches) {
    __shared__ unsigned int local_matches;
    if(threadIdx.x==0) local_matches=0;
    __syncthreads();
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<h*w) {
        if(i%w<w-1 && similar(a,i,i+1,t)) {join(p,i,i+1);atomicAdd(&local_matches,1U);}
        if(i/w<h-1 && similar(a,i,i+w,t)) {join(p,i,i+w);atomicAdd(&local_matches,1U);}
    }
    __syncthreads();
    if(threadIdx.x==0 && local_matches) atomicAdd(matches,(unsigned long long)local_matches);
}
__global__ void count_roots(const int* p,int* labels,int* counts,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) {int r=root((volatile int*)p,i);labels[i]=r;atomicAdd(counts+r,1);}
}
__device__ int bucket(int size) {
    if(size<4) return -1;
    if(size<=8) return size-4;
    int b=5;while(size>=16 && b<15) {size/=2;b++;}return b;
}
__global__ void reduce_components(const int* counts,unsigned long long* winners,
                                  unsigned long long* hist,int n) {
    __shared__ unsigned int bins[96];
    if(threadIdx.x<96) bins[threadIdx.x]=0;
    __syncthreads();
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n && counts[i]>0) {
        int s=counts[i],bin=s-1;
        if(s>64) {int v=s,log=0;while(v>1){v>>=1;log++;}bin=64+log-6;}
        atomicAdd(bins+bin,1U);
        int b=bucket(s);
        if(b>=0) atomicMax(winners+b,((unsigned long long)s<<32)|(unsigned int)(n-1-i));
    }
    __syncthreads();
    if(threadIdx.x<96 && bins[threadIdx.x]) atomicAdd(hist+threadIdx.x,(unsigned long long)bins[threadIdx.x]);
}
__global__ void lines(const unsigned char* a,int h,int w,int t,unsigned long long* winners) {
    int index=blockDim.x*blockIdx.x+threadIdx.x;
    if(index>=h+w) return;
    bool horizontal=index<h;
    int len=horizontal?w:h,step=horizontal?1:w;
    int start=horizontal?index*w:index-h,run=1,origin=start;
    for(int j=1;j<=len;j++) {
        int p=start+j*step;
        if(j<len && similar(a,p,p-step,t)) {run++;continue;}
        if(run>=4) atomicMax(winners+(horizontal?16:17),
           ((unsigned long long)run<<32)|(unsigned int)(h*w-1-origin));
        origin=p;run=1;
    }
}
}
