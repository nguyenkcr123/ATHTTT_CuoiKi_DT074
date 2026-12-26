import jakarta.servlet.http.HttpServletRequest;
import javax.xml.xpath.*;
import org.w3c.dom.Document;

public class XpathExample {
    public String lookup(HttpServletRequest request, Document document) throws Exception {
        String user = request.getParameter("user");
        XPath xpath = XPathFactory.newInstance().newXPath();
        xpath.setXPathVariableResolver(name -> "user".equals(name.getLocalPart()) ? user : null);
        return xpath.evaluate("/users/user[@name=$user]/id", document);
    }
}
