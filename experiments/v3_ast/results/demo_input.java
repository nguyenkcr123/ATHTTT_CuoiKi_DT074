








public class CASE_ID extends HttpServlet {
	
	private static final long serialVersionUID = 1L;
	
	@Override
	public void doGet(HttpServletRequest request, HttpServletResponse response) throws ServletException, IOException {
		doPost(request, response);
	}

	@Override
	public void doPost(HttpServletRequest request, HttpServletResponse response) throws ServletException, IOException {
	
		String param = "";
		java.util.Enumeration<String> headerNames = request.getHeaderNames();
		if (headerNames.hasMoreElements()) {
			param = headerNames.nextElement();  
		}

		String bar = doSomething(param);
		
		Object[] obj = { "a", "b"};
		
		response.getWriter().printf(bar,obj);
	}   
	
	private static String doSomething(String param) throws ServletException, IOException {

		 
		String a40481 = param;  
		StringBuilder b40481 = new StringBuilder(a40481);   
		b40481.append(" SafeStuff");  
		b40481.replace(b40481.length()-"Chars".length(),b40481.length(),"Chars");  
		java.util.HashMap<String,Object> map40481 = new java.util.HashMap<String,Object>();
		map40481.put("key40481", b40481.toString());  
		String c40481 = (String)map40481.get("key40481");  
		String d40481 = c40481.substring(0,c40481.length()-1);  
		String e40481 = new String( new sun.misc.BASE64Decoder().decodeBuffer( 
		    new sun.misc.BASE64Encoder().encode( d40481.getBytes() ) ));  
		String f40481 = e40481.split(" ")[0];  
		org.owasp.benchmark.helpers.ThingInterface thing = org.owasp.benchmark.helpers.ThingFactory.createThing();
		String g40481 = "barbarians_at_the_gate";   
		String bar = thing.doSomething(g40481);  
	
		return bar;	
	}
}
