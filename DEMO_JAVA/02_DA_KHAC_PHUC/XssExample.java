import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;

public class XssExample {
    public void display(HttpServletRequest request, HttpServletResponse response) throws Exception {
        response.setContentType("text/html;charset=UTF-8");
        String requested = request.getParameter("name");
        String name;
        if ("alice".equals(requested)) {
            name = "Alice";
        } else {
            name = "Guest";
        }
        response.getWriter().println("<p>Hello " + name + "</p>");
    }
}
