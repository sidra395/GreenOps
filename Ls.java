import java.io.File; public class Ls{public static void main(String[] a){for(File f:new File(a[0]).listFiles())System.out.println(f.getName());}}
