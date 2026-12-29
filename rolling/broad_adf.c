// Same lag-0..5 BIC and final ADF regression as rank.py. Compile locally with clang -O3.
// In an AR(p), testing sum(phi)=1 is the ADF t test with p-1 lagged changes.
// Projection on a constant is needed for individual stock diagnostics only.
#include <math.h>
#include <stdint.h>
#include <float.h>

static double fit(const double *e, int n, int intercept, int *lag) {
    double g[7][7], sums[7]={0};
    for (int j=0; j<=6; j++) {
        double dot=0;
        for (int t=6; t<n; t++) dot+=e[t]*e[t-j];
        g[0][j]=dot;
    }
    // Shift both vectors one day left, correcting the two boundary observations.
    for (int i=1; i<=6; i++)
        for (int j=i; j<=6; j++)
            g[i][j]=g[i-1][j-1] + e[6-i]*e[6-j] - e[n-i]*e[n-j];
    if (intercept) {
        for (int t=6;t<n;t++) sums[0]+=e[t];
        for (int i=1;i<=6;i++) sums[i]=sums[i-1]+e[6-i]-e[n-i];
    }
    int p=6;
    double best=INFINITY;
    for (int pass=0;pass<2;pass++) {
        const int start=pass?p:6, obs=n-start;
        if (pass) {
            for (int t=start;t<6;t++)
                for (int i=0;i<=p;i++) {
                    sums[i]+=e[t-i];
                    for (int j=i;j<=p;j++) g[i][j]+=e[t-i]*e[t-j];
                }
        }
        double a[7][7];
        for (int i=0;i<=p;i++)
            for (int j=i;j<=p;j++)
                a[i][j]=g[i][j]-(intercept?sums[i]*sums[j]/obs:0);
        double rss=a[0][0], effect=-1, variance=0, weights[7];
        // Incremental Cholesky solves give RSS for each nested model.
        for (int k=1;k<=p;k++) {
            double w=1, response=a[0][k];
            for (int j=k;j<=p;j++) {
                double v=a[k][j];
                for (int i=1;i<k;i++) v-=a[i][k]*a[i][j];
                a[k][j]=(j==k)?sqrt(v):v/a[k][k];
            }
            for (int i=1;i<k;i++) {
                response-=a[i][k]*a[0][i];
                w-=a[i][k]*weights[i];
            }
            a[0][k]=response/a[k][k];
            weights[k]=w/a[k][k];
            rss-=a[0][k]*a[0][k];
            if (!(rss>0) || !isfinite(rss)) return NAN;
            effect+=weights[k]*a[0][k];
            variance+=weights[k]*weights[k];
            if (!pass) {
                double bic=obs*log(rss/obs)+k*log(obs);
                if (bic<best) { best=bic; *lag=k-1; }
            }
        }
        if (pass) return effect/sqrt(variance*rss/(obs-p-intercept));
        p=*lag+1;
    }
    return NAN;
}

void pairs(const double *z, int n, int first, int end, int stocks,
           double *stat, uint8_t *lags) {
    double e[n];
    for (int i=first;i<end;i++) {
        const double *y=z+i*n;
        double yy=0;
        for (int t=0;t<n;t++) yy+=y[t]*y[t];
        int64_t pos=(int64_t)i*(2*stocks-i-1)/2;
        for (int j=i+1;j<stocks;j++,pos++) {
            const double *x=z+j*n;
            double xy=0,xx=0;
            for (int t=0;t<n;t++) { xy+=x[t]*y[t]; xx+=x[t]*x[t]; }
            double b=xy/xx;
            for (int t=0;t<n;t++) e[t]=y[t]-b*x[t];
            // Same numerical eligibility screen for both methods: guard against
            // near-perfect collinearity (statsmodels) and near-zero spread variance.
            double ss=yy-xy*b;
            if (ss<=100*sqrt(DBL_EPSILON)*yy || ss<=1e-8*(n-1)) {
                stat[pos]=NAN;
                lags[pos]=255;
                continue;
            }
            int lag=0;
            stat[pos]=fit(e,n,0,&lag);
            lags[pos]=lag;
        }
    }
}

void diagnostics(const double *z,int n,int stocks,double *out) {
    double diff[n-1];
    for (int i=0;i<stocks;i++) {
        int lag=0;
        const double *x=z+i*n;
        for (int t=1;t<n;t++) diff[t-1]=x[t]-x[t-1];
        out[2*i]=fit(x,n,1,&lag);
        out[2*i+1]=fit(diff,n-1,1,&lag);
    }
}
