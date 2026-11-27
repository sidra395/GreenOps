package org.apache.commons.math3.stat.regression;
/** Minimal OLS y = b0 + b1 x (stand-in for commons-math3 SimpleRegression). */
public class SimpleRegression {
  private double sx,sy,sxx,sxy; private long n;
  public void addData(double x,double y){sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;n++;}
  public double getSlope(){ if(n<2) return Double.NaN; double d=n*sxx-sx*sx; if(Math.abs(d)<1e-300) return Double.NaN; return (n*sxy-sx*sy)/d; }
  public double getIntercept(){ return (sy-getSlope()*sx)/n; }
  public double predict(double x){ return getIntercept()+getSlope()*x; }
  public RegressionResults regress(){ return new RegressionResults(new double[]{getIntercept(),getSlope()}); }
}
