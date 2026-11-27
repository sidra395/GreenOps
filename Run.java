import org.cloudbus.cloudsim.examples.power.planetlab.PlanetLabRunner;
/** Usage: Run <workloadDir> <workload> <alloc> <selection> <param> */
public class Run { public static void main(String[] a) throws Exception {
  new PlanetLabRunner(true,false,a[0],"output",a[1],a[2],a[3],a[4]); } }
