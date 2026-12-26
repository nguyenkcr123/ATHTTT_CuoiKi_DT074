import jakarta.servlet.http.HttpServletRequest;
import java.io.File;
import java.nio.file.*;

public class PathExample {
    public String read(HttpServletRequest request, Path base) throws Exception {
        String name = request.getParameter("file");
        Path root = base.toRealPath();
        Path target = root.resolve(name).toRealPath();
        if (!target.startsWith(root) || !Files.isRegularFile(target)) {
            throw new SecurityException("Path outside permitted directory");
        }
        return Files.readString(target);
    }
}
