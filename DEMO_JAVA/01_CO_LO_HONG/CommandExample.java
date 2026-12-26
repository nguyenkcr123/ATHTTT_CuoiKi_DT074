import jakarta.servlet.http.HttpServletRequest;

public class CommandExample {
    public Process run(HttpServletRequest request) throws Exception {
        String command = request.getParameter("command");
        return Runtime.getRuntime().exec(command);
    }
}
