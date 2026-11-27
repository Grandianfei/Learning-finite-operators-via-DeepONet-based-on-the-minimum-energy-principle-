import com.comsol.model.MeshData;
import com.comsol.model.MeshSequence;
import com.comsol.model.Model;
import com.comsol.model.NumericalFeature;
import com.comsol.model.util.ModelUtil;
import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * Paired COMSOL 6.0 online query benchmark harness (Table 2 and Table S4b).
 *
 * Compiled with `comsolcompile` and invoked via `comsol batch` by
 * `src/benchmark_comsol_workflow.py`. For each requested excitation triple
 * (w_a, w_b, alpha), measures:
 *   1. Parameter update, FEM assembly, and direct linear-system solve time,
 *   2. Field interpolation onto the shared 65 x 65 interior probe grid.
 */
public class ComsolWorkflow {
    private static List<String> readLines(Path path) throws Exception {
        return Files.readAllLines(path, StandardCharsets.UTF_8);
    }

    private static double[][] readCoordinates(Path path) throws Exception {
        List<String> lines = readLines(path);
        double[][] points = new double[2][lines.size()];
        for (int i = 0; i < lines.size(); i++) {
            String[] point = lines.get(i).split(",");
            points[0][i] = Double.parseDouble(point[0]);
            points[1][i] = Double.parseDouble(point[1]);
        }
        return points;
    }

    private static void exportMesh(MeshSequence mesh, Path outputDir) throws Exception {
        MeshData data = mesh.data();
        data.transferMesh();
        double[][] xy = data.getVertex();
        int[][] triangles = data.getElem("tri");
        BufferedWriter vertices = Files.newBufferedWriter(outputDir.resolve("vertices.csv"));
        BufferedWriter elements = Files.newBufferedWriter(outputDir.resolve("triangles.csv"));
        try {
            for (int i = 0; i < xy[0].length; i++) {
                vertices.write(xy[0][i] + "," + xy[1][i] + "\n");
            }
            for (int i = 0; i < triangles[0].length; i++) {
                elements.write(triangles[0][i] + "," + triangles[1][i] + "," + triangles[2][i] + "\n");
            }
        } finally {
            vertices.close();
            elements.close();
        }
    }

    public static void main(String[] args) throws Exception {
        Path root = Paths.get(".");
        List<String> settings = readLines(root.resolve("native_settings.txt"));
        Model model = ModelUtil.load("workflow", settings.get(0));
        MeshSequence mesh = model.component("comp1").mesh("mesh1");
        int refinements = Integer.parseInt(settings.get(1));
        int expectedDofs = Integer.parseInt(settings.get(2));
        int warmups = Integer.parseInt(settings.get(3));

        if (refinements > 0) {
            mesh.create("revRef", "Refine");
            mesh.feature("revRef").set("numrefine", refinements);
        }
        mesh.run();
        exportMesh(mesh, root);

        NumericalFeature probe = model.result().numerical().create("revWorkflowProbe", "Interp");
        probe.set("data", "dset1");
        probe.set("expr", new String[]{"real(comp1.Ez)"});
        double[][] points = readCoordinates(root.resolve("points.csv"));
        probe.setInterpolationCoordinates(points);

        List<String> requests = readLines(root.resolve("requests.csv"));
        BufferedWriter timings = Files.newBufferedWriter(root.resolve("comsol_times.csv"));
        BufferedWriter fields = Files.newBufferedWriter(root.resolve("comsol_fields.csv"));
        try {
            timings.write("sample_id,dofs,update_assemble_solve_s,extract_s,query_s\n");
            for (int i = 1; i < requests.size(); i++) {
                String[] sample = requests.get(i).split(",");
                long tStart = System.nanoTime();
                model.param().set("wa", sample[1] + "[m]");
                model.param().set("wb", sample[2] + "[m]");
                model.param().set("theta", sample[3]);
                model.sol("sol1").runAll();
                long tSolved = System.nanoTime();
                double[] field = probe.getData(0)[0];
                long tFinished = System.nanoTime();

                if (field.length != points[0].length) {
                    throw new IllegalStateException("Probe coordinate count mismatch.");
                }
                if (i == 1 && model.sol("sol1").getU().length != expectedDofs) {
                    throw new IllegalStateException(
                            "Unexpected FEM DoFs: " + model.sol("sol1").getU().length + " vs " + expectedDofs);
                }
                if (i <= warmups) {
                    continue;
                }
                timings.write(
                        sample[0] + "," + expectedDofs + ","
                                + (tSolved - tStart) * 1e-9 + ","
                                + (tFinished - tSolved) * 1e-9 + ","
                                + (tFinished - tStart) * 1e-9 + "\n");
                fields.write(sample[0]);
                for (double value : field) {
                    fields.write("," + value);
                }
                fields.write("\n");
                timings.flush();
                fields.flush();
            }
        } finally {
            timings.close();
            fields.close();
        }
    }
}
