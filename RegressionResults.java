package org.apache.commons.math3.stat.regression;
public class RegressionResults { private final double[] b; public RegressionResults(double[] b){this.b=b;} public double[] getParameterEstimates(){return b.clone();} }
