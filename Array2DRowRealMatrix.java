package org.apache.commons.math3.linear;
public class Array2DRowRealMatrix { private final double[][] d; public Array2DRowRealMatrix(double[][] d){this.d=d;}
 public Array2DRowRealMatrix transpose(){ int r=d.length,c=d[0].length; double[][] t=new double[c][r]; for(int i=0;i<r;i++)for(int j=0;j<c;j++)t[j][i]=d[i][j]; return new Array2DRowRealMatrix(t);} public double[][] getData(){return d;} }
