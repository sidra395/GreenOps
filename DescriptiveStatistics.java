package org.apache.commons.math3.stat.descriptive;
import java.util.*;
/** Minimal stand-in for commons-math3 DescriptiveStatistics (legacy percentile estimator, as in commons-math3 3.x default). */
public class DescriptiveStatistics {
  private final ArrayList<Double> v=new ArrayList<Double>();
  public void addValue(double d){v.add(d);}
  public long getN(){return v.size();}
  public double getPercentile(double p){
    int n=v.size(); if(n==0) return Double.NaN; if(n==1) return v.get(0);
    double[] a=new double[n]; for(int i=0;i<n;i++)a[i]=v.get(i); Arrays.sort(a);
    double pos=p*(n+1)/100.0; double fpos=Math.floor(pos); int ip=(int)fpos; double d=pos-fpos;
    if(pos<1) return a[0]; if(pos>=n) return a[n-1];
    double lower=a[ip-1], upper=a[ip]; return lower+d*(upper-lower);
  }
  public double getMean(){double s=0;for(double d:v)s+=d;return v.isEmpty()?Double.NaN:s/v.size();}
}
