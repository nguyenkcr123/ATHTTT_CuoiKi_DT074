import javax.servlet.http.HttpServletRequest;
import java.sql.Statement;

public class SqlInjection {
    public void lookup(HttpServletRequest request, Statement statement) throws Exception {
        String user = request.getParameter("user");
        String query = "SELECT * FROM users WHERE name = '" + user + "'";
        statement.executeQuery(query);
    }
}
