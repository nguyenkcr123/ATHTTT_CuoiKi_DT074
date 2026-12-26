import jakarta.servlet.http.HttpServletRequest;
import java.io.File;
import java.nio.file.*;

public class PathExample {
    public String read(HttpServletRequest request, Path base) throws Exception {
        String name = request.getParameter("file");
        File target = new File(base.toString(), name);
        return Files.readString(target.toPath());
    }
}
