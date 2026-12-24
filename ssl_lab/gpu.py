"""OpenCL kernels (single precision). Kernel source is generated from the same lattice as the C++ core."""
import numpy as np

C19 = np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],[1,1,0],[-1,-1,0],[1,-1,0],[-1,1,0],
                [1,0,1],[-1,0,-1],[1,0,-1],[-1,0,1],[0,1,1],[0,-1,-1],[0,1,-1],[0,-1,1]])
W19 = np.array([1/3] + [1/18]*6 + [1/36]*12)


def device():
    """First OpenCL GPU, or None."""
    try:
        import pyopencl as cl
        for p in cl.get_platforms():
            for d in p.get_devices(cl.device_type.GPU):
                return d
    except Exception:  # no OpenCL runtime or driver on this machine
        pass
    return None


def info():
    d = device()
    if d is None:
        return None
    return dict(name=d.name.strip(), version=d.version.strip(), units=d.max_compute_units, mhz=d.max_clock_frequency,
                memory=d.global_mem_size, max_alloc=d.max_mem_alloc_size, fp64="cl_khr_fp64" in d.extensions)


def _lin(c, v=("ux", "uy", "uz")):
    s = "".join(("+" if a > 0 else "-") + n for a, n in zip(c, v) if a)
    return s.lstrip("+") or "0.0f"


def _lbm_source():
    L = ["__kernel void step(__global const float* f, __global float* g, __global const uchar* m,",
         " const float wp, const float wm, const float fx, const float fy, const float fz){",
         " const int X=get_global_size(0),Y=get_global_size(1),Z=get_global_size(2);",
         " const int x=get_global_id(0),y=get_global_id(1),z=get_global_id(2); const int N=X*Y*Z,i=(z*Y+y)*X+x;",
         " if(m[i]) return;",
         " const int xp=x+1==X?0:x+1,xm=x?x-1:X-1,yp=y+1==Y?0:y+1,ym=y?y-1:Y-1,zp=z+1==Z?0:z+1,zm=z?z-1:Z-1; int j;",
         " const float f0=f[i];"]
    pick = {0: "", 1: "m", -1: "p"}  # pull from the upstream neighbour
    for q in range(1, 19):
        a, b, c = C19[q]
        o = q + 1 if q % 2 else q - 1
        L.append(f" j=(z{pick[c]}*Y+y{pick[b]})*X+x{pick[a]}; const float f{q}=m[j]?f[{o}*N+i]:f[{q}*N+j];")
    L.append(" const float rho=" + "+".join(f"f{q}" for q in range(19)) + ";")
    for k, n in enumerate("xyz"):
        L.append(f" const float u{n}=" + "".join(("+" if C19[q][k] > 0 else "-") + f"f{q}" for q in range(19) if C19[q][k])
                 + f"+0.5f*f{n};")
    L += [" const float us=1.5f*(ux*ux+uy*uy+uz*uz), uF=ux*fx+uy*fy+uz*fz, kp=1-0.5f*wp, km=1-0.5f*wm; float cu,cF,P,M;",
          f" g[i]=f0-wp*(f0-{W19[0]:.9f}f*(rho-us))-kp*{W19[0]:.9f}f*3*uF;"]
    for q in range(1, 19, 2):
        w = f"{W19[q]:.9f}f"
        L.append(f" cu={_lin(C19[q])}; cF={_lin(C19[q], ('fx', 'fy', 'fz'))};"
                 f" P=wp*(0.5f*(f{q}+f{q+1})-{w}*(rho+4.5f*cu*cu-us))-kp*{w}*(9*cu*cF-3*uF);"
                 f" M=wm*(0.5f*(f{q}-f{q+1})-{w}*3*cu)-km*{w}*3*cF;"
                 f" g[{q}*N+i]=f{q}-P-M; g[{q+1}*N+i]=f{q+1}-P+M;")
    return "\n".join(L + ["}"])


class LBM3D:
    """D3Q19 solver on the GPU. Matches core.lbm for float32 with stationary walls."""

    def __init__(self, mask, f):
        import pyopencl as cl
        self.cl = cl
        self.ctx = cl.Context([device()])
        self.q = cl.CommandQueue(self.ctx)
        self.kernel = cl.Kernel(cl.Program(self.ctx, _lbm_source()).build(), "step")
        mf = cl.mem_flags
        self.shape = mask.shape[::-1]
        self.m = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=mask)
        self.f = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=f)
        self.g = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros_like(f))

    def run(self, tau, force, steps):
        wm = 1 / (0.5 + (3 / 16) / (tau - 0.5))
        a = [np.float32(v) for v in (1 / tau, wm, *force)]
        for s in range(steps):
            self.kernel(self.q, self.shape, None, self.f, self.g, self.m, *a)
            self.f, self.g = self.g, self.f
            if s % 50 == 49:  # keep the queue short so the desktop stays responsive
                self.q.finish()
        self.q.finish()

    def read(self, f):
        self.cl.enqueue_copy(self.q, f, self.f)
        return f


MC_SOURCE = """
__kernel void ball(__global uint* hits, const uint seed, const uint lo, const uint hi, const int d, const int per){
  ulong i=(((ulong)hi<<32)|lo)+(ulong)get_global_id(0)*per; uint h=0;
  for(int n=0;n<per;n++,i++){ float s=0;
    for(int j=0;j<d;j+=4){
      uint c0=(uint)i,c1=(uint)(i>>32),c2=j,c3=0,k0=seed,k1=0;
      for(int r=0;r<10;r++){
        uint ah=mul_hi(0xD2511F53u,c0),al=0xD2511F53u*c0,bh=mul_hi(0xCD9E8D57u,c2),bl=0xCD9E8D57u*c2;
        uint n0=bh^c1^k0,n2=ah^c3^k1; c1=bl;c3=al;c0=n0;c2=n2;k0+=0x9E3779B9u;k1+=0xBB67AE85u; }
      uint c[4]={c0,c1,c2,c3};
      for(int k=0;k<4&&j+k<d;k++){ float u=(float)(c[k]>>8)*(1.0f/16777216.0f); s+=u*u; } }
    h+=s<1.0f; }
  hits[get_global_id(0)]=h; }
"""


class BallMC:
    def __init__(self, items=1 << 16, per=256):
        import pyopencl as cl
        self.cl, self.items, self.per = cl, items, per
        self.ctx = cl.Context([device()])
        self.q = cl.CommandQueue(self.ctx)
        self.kernel = cl.Kernel(cl.Program(self.ctx, MC_SOURCE).build(), "ball")
        self.out = np.zeros(items, np.uint32)
        self.buf = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, self.out.nbytes)
        self.batch = items * per

    def hits(self, d, start, seed):
        """Points inside the ball for samples start .. start + self.batch."""
        self.kernel(self.q, (self.items,), None, self.buf, np.uint32(seed), np.uint32(start & 0xFFFFFFFF),
                    np.uint32(start >> 32), np.int32(d), np.int32(self.per))
        self.cl.enqueue_copy(self.q, self.out, self.buf)
        return int(self.out.sum(dtype=np.int64))
