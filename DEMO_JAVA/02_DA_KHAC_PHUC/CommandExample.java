import jakarta.servlet.http.HttpServletRequest;

public class CommandExample {
    public Process run(HttpServletRequest request) throws Exception {
        String action = request.getParameter("action");
        if (!"version".equals(action)) {
            throw new IllegalArgumentException("Unsupported action");
        }
        String javaExecutable = java.nio.file.Path.of(System.getProperty("java.home"), "bin", "java").toString();
        return new ProcessBuilder(javaExecutable, "-version").start();
    }
}
